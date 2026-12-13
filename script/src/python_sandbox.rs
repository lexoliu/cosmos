use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use anyhow::{Context, anyhow, bail};
use rustc_hash::{FxHashMap, FxHashSet};
use rustpython_compiler::{CompileOpts as PythonCompileOpts, Mode as PythonCompileMode};
use rustpython_vm::builtins::{
    PyBaseExceptionRef, PyByteArray, PyBytes, PyDict, PyDictRef, PyFrozenSet, PyInt, PyList,
    PyModule, PySet, PyStr, PyStrRef, PyTuple,
};
use rustpython_vm::bytecode::{
    Arg, BinaryOperator, CodeObject, CodeUnit, ConstantData, Instruction, Label, OpArg, OpArgState,
    OpArgType,
};
use rustpython_vm::function::{ArgBytesLike, ArgIterable, FuncArgs, OptionalArg};
use rustpython_vm::scope::Scope as PythonScope;
use rustpython_vm::{
    AsObject, Interpreter as PythonInterpreter, PyObject, PyObjectRef, PyResult, TryFromObject,
    VirtualMachine as PythonVm,
};

use cosmos_core::script::ScriptLanguage;

use crate::api::{
    CreatureInfo, HohmannPlan, OrbitElements, RadarContact, ScriptLogLevel, ScriptVec3,
};
use crate::component_api::{PYTHON_CAPABILITY_MODULES, WIT_CAPABILITIES};
use crate::host::{
    HostBridgeState, ProcessorInstance, ScriptTickContext, ScriptTickResult, checked_i16_arg,
};
use crate::quota::{CircuitBreaker, ScriptRuntimeBudget};

const MAX_PYTHON_RECURSION_DEPTH: usize = 64;
const MAX_STRAIGHT_LINE_BLOCK_LEN: usize = 64;
const MEMORY_AUDIT_STEP_INTERVAL: u64 = 32;
const MAX_BIGINT_BITS: usize = 65_536;
const BASE_OBJECT_OVERHEAD_BYTES: usize = 64;

const INTERNAL_STEP_FN: &str = "$cosmos_step";
const INTERNAL_MUL_FN: &str = "$cosmos_mul";
const INTERNAL_IMUL_FN: &str = "$cosmos_imul";
const INTERNAL_ADD_FN: &str = "$cosmos_add";
const INTERNAL_IADD_FN: &str = "$cosmos_iadd";
const INTERNAL_POW_FN: &str = "$cosmos_pow";
const INTERNAL_IPOW_FN: &str = "$cosmos_ipow";
const INTERNAL_LSHIFT_FN: &str = "$cosmos_lshift";
const INTERNAL_ILSHIFT_FN: &str = "$cosmos_ilshift";

const FORBIDDEN_BUILTINS: &[&str] = &[
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "exit",
    "globals",
    "locals",
    "vars",
    "memoryview",
];

/// Deterministic per-interpreter bytecode step and heap memory guard.
///
/// Active during BOTH top-level module load and every `tick()` invocation without any
/// wall-clock timer or background OS thread.
#[derive(Debug)]
struct PythonBudgetState {
    remaining_steps: u64,
    steps_since_audit: u64,
    max_memory_bytes: usize,
    tick_allocated_bytes: usize,
    exhausted_error: Option<BudgetExhaustion>,
    root_globals: Option<PyDictRef>,
}

#[derive(Debug, Clone)]
enum BudgetExhaustion {
    Steps,
    Memory { requested: usize, limit: usize },
}

impl PythonBudgetState {
    const fn new(max_memory_bytes: usize) -> Self {
        Self {
            remaining_steps: 0,
            steps_since_audit: 0,
            max_memory_bytes,
            tick_allocated_bytes: 0,
            exhausted_error: None,
            root_globals: None,
        }
    }

    const fn arm(&mut self, step_budget: u64, max_memory_bytes: usize) {
        self.remaining_steps = step_budget;
        self.steps_since_audit = 0;
        self.max_memory_bytes = max_memory_bytes;
        self.tick_allocated_bytes = 0;
        self.exhausted_error = None;
    }

    fn set_root_globals(&mut self, globals: PyDictRef) {
        self.root_globals = Some(globals);
    }

    fn make_exception(vm: &PythonVm, kind: &BudgetExhaustion) -> PyBaseExceptionRef {
        match kind {
            BudgetExhaustion::Steps => vm.new_exception_msg(
                vm.ctx.exceptions.base_exception_type.to_owned(),
                "python script exceeded deterministic step budget".to_owned(),
            ),
            BudgetExhaustion::Memory { requested, limit } => vm.new_exception_msg(
                vm.ctx.exceptions.memory_error.to_owned(),
                format!(
                    "python script exceeded memory limit ({requested} bytes > max {limit} bytes)"
                ),
            ),
        }
    }

    fn charge_steps(&mut self, steps: u64, vm: &PythonVm) -> PyResult<()> {
        if let Some(ref exhausted) = self.exhausted_error {
            return Err(Self::make_exception(vm, exhausted));
        }
        let cost = steps.max(1);
        if cost > self.remaining_steps {
            self.remaining_steps = 0;
            let err = BudgetExhaustion::Steps;
            self.exhausted_error = Some(err.clone());
            return Err(Self::make_exception(vm, &err));
        }
        self.remaining_steps -= cost;
        self.steps_since_audit = self.steps_since_audit.saturating_add(cost);
        if self.steps_since_audit >= MEMORY_AUDIT_STEP_INTERVAL {
            self.steps_since_audit = 0;
            self.audit_live_memory(vm)?;
        }
        Ok(())
    }

    fn check_allocation(&mut self, bytes: usize, vm: &PythonVm) -> PyResult<()> {
        if let Some(ref exhausted) = self.exhausted_error {
            return Err(Self::make_exception(vm, exhausted));
        }
        let next = self.tick_allocated_bytes.saturating_add(bytes);
        if bytes > self.max_memory_bytes || next > self.max_memory_bytes {
            let err = BudgetExhaustion::Memory {
                requested: next.max(bytes),
                limit: self.max_memory_bytes,
            };
            self.exhausted_error = Some(err.clone());
            return Err(Self::make_exception(vm, &err));
        }
        self.tick_allocated_bytes = next;
        Ok(())
    }

    fn audit_live_memory(&mut self, vm: &PythonVm) -> PyResult<()> {
        if let Some(ref exhausted) = self.exhausted_error {
            return Err(Self::make_exception(vm, exhausted));
        }
        let mut visited = FxHashSet::default();
        let mut total_bytes: usize = 0;
        let limit = self.max_memory_bytes;

        if let Some(ref globals) = self.root_globals {
            measure_object(globals.as_object(), &mut visited, &mut total_bytes, limit);
            if total_bytes > limit {
                let err = BudgetExhaustion::Memory {
                    requested: total_bytes,
                    limit,
                };
                self.exhausted_error = Some(err.clone());
                return Err(Self::make_exception(vm, &err));
            }
        }

        // Also walk active frames' locals/fastlocals so in-flight local memory bombs are caught
        // even before being assigned to a module global.
        let frames = vm.frames.borrow();
        for frame in frames.iter() {
            for local in frame.fastlocals.lock().iter().flatten() {
                measure_object(local.as_ref(), &mut visited, &mut total_bytes, limit);
                if total_bytes > limit {
                    let err = BudgetExhaustion::Memory {
                        requested: total_bytes,
                        limit,
                    };
                    self.exhausted_error = Some(err.clone());
                    return Err(Self::make_exception(vm, &err));
                }
            }
            measure_object(
                frame.locals.as_object(),
                &mut visited,
                &mut total_bytes,
                limit,
            );
            if total_bytes > limit {
                let err = BudgetExhaustion::Memory {
                    requested: total_bytes,
                    limit,
                };
                self.exhausted_error = Some(err.clone());
                return Err(Self::make_exception(vm, &err));
            }
        }

        Ok(())
    }
}

/// Deterministic reachable-object memory estimator with cycle detection and early abort.
fn measure_object(obj: &PyObject, visited: &mut FxHashSet<usize>, total: &mut usize, limit: usize) {
    if *total > limit {
        return;
    }
    let id = obj.get_id();
    if !visited.insert(id) {
        return;
    }
    // Skip host capability modules & builtins themselves.
    if obj.payload::<PyModule>().is_some() {
        return;
    }

    *total = total.saturating_add(BASE_OBJECT_OVERHEAD_BYTES);
    if *total > limit {
        return;
    }

    if let Some(s) = obj.payload::<PyStr>() {
        *total = total.saturating_add(s.byte_len());
    } else if let Some(b) = obj.payload::<PyBytes>() {
        *total = total.saturating_add(b.as_bytes().len());
    } else if let Some(ba) = obj.payload::<PyByteArray>() {
        *total = total.saturating_add(ba.borrow_buf().len());
    } else if let Some(i) = obj.payload::<PyInt>() {
        let bits = usize::try_from(i.as_bigint().bits()).unwrap_or(usize::MAX);
        *total = total.saturating_add(bits / 8);
    } else if let Some(list) = obj.payload::<PyList>() {
        let vec = list.borrow_vec();
        *total = total.saturating_add(vec.len().saturating_mul(std::mem::size_of::<PyObjectRef>()));
        if *total > limit {
            return;
        }
        for elem in vec.iter() {
            measure_object(elem.as_ref(), visited, total, limit);
            if *total > limit {
                return;
            }
        }
    } else if let Some(tuple) = obj.payload::<PyTuple>() {
        let slice = tuple.as_slice();
        *total = total.saturating_add(
            slice
                .len()
                .saturating_mul(std::mem::size_of::<PyObjectRef>()),
        );
        if *total > limit {
            return;
        }
        for elem in slice {
            measure_object(elem.as_ref(), visited, total, limit);
            if *total > limit {
                return;
            }
        }
    } else if let Some(dict) = obj.payload::<PyDict>() {
        let len = dict.len();
        *total = total.saturating_add(len.saturating_mul(48));
        if *total > limit {
            return;
        }
        for (k, v) in dict {
            measure_object(k.as_ref(), visited, total, limit);
            if *total > limit {
                return;
            }
            measure_object(v.as_ref(), visited, total, limit);
            if *total > limit {
                return;
            }
        }
    } else if let Some(set) = obj.payload::<PySet>() {
        let elements = set.elements();
        *total = total.saturating_add(elements.len().saturating_mul(32));
        if *total > limit {
            return;
        }
        for elem in elements {
            measure_object(elem.as_ref(), visited, total, limit);
            if *total > limit {
                return;
            }
        }
    } else if let Some(fset) = obj.payload::<PyFrozenSet>() {
        let elements = fset.elements();
        *total = total.saturating_add(elements.len().saturating_mul(32));
        if *total > limit {
            return;
        }
        for elem in elements {
            measure_object(elem.as_ref(), visited, total, limit);
            if *total > limit {
                return;
            }
        }
    } else if let Some(dict) = obj.dict() {
        measure_object(dict.as_object(), visited, total, limit);
    }
}

/// Estimates bytes that a sequence/string repetition `seq * n` or `n * seq` would allocate.
fn estimate_mul_allocation(a: &PyObjectRef, b: &PyObjectRef) -> Option<usize> {
    if let Some((seq, count_obj)) = extract_seq_and_int(a, b)
        && let Some(count) = positive_usize(count_obj)
    {
        if let Some(s) = seq.payload::<PyStr>() {
            return Some(s.byte_len().saturating_mul(count));
        }
        if let Some(bytes) = seq.payload::<PyBytes>() {
            return Some(bytes.as_bytes().len().saturating_mul(count));
        }
        if let Some(ba) = seq.payload::<PyByteArray>() {
            return Some(ba.borrow_buf().len().saturating_mul(count));
        }
        if let Some(list) = seq.payload::<PyList>() {
            return Some(
                list.borrow_vec()
                    .len()
                    .saturating_mul(count)
                    .saturating_mul(std::mem::size_of::<PyObjectRef>() + 8),
            );
        }
        if let Some(tuple) = seq.payload::<PyTuple>() {
            return Some(
                tuple
                    .as_slice()
                    .len()
                    .saturating_mul(count)
                    .saturating_mul(std::mem::size_of::<PyObjectRef>() + 8),
            );
        }
    }
    None
}

fn extract_seq_and_int<'a>(
    a: &'a PyObjectRef,
    b: &'a PyObjectRef,
) -> Option<(&'a PyObjectRef, &'a PyInt)> {
    if let Some(int_b) = b.payload::<PyInt>()
        && a.payload::<PyInt>().is_none()
    {
        return Some((a, int_b));
    }
    if let Some(int_a) = a.payload::<PyInt>()
        && b.payload::<PyInt>().is_none()
    {
        return Some((b, int_a));
    }
    None
}

fn positive_usize(int_obj: &PyInt) -> Option<usize> {
    let big = int_obj.as_bigint();
    if big <= &0u32.into() {
        return Some(0);
    }
    usize::try_from(big).ok().or(Some(usize::MAX))
}

fn estimate_add_allocation(a: &PyObjectRef, b: &PyObjectRef) -> Option<usize> {
    if let (Some(sa), Some(sb)) = (a.payload::<PyStr>(), b.payload::<PyStr>()) {
        return Some(sa.byte_len().saturating_add(sb.byte_len()));
    }
    if let (Some(ba), Some(bb)) = (a.payload::<PyBytes>(), b.payload::<PyBytes>()) {
        return Some(ba.as_bytes().len().saturating_add(bb.as_bytes().len()));
    }
    if let (Some(ba), Some(bb)) = (a.payload::<PyByteArray>(), b.payload::<PyByteArray>()) {
        return Some(ba.borrow_buf().len().saturating_add(bb.borrow_buf().len()));
    }
    if let (Some(la), Some(lb)) = (a.payload::<PyList>(), b.payload::<PyList>()) {
        return Some(
            la.borrow_vec()
                .len()
                .saturating_add(lb.borrow_vec().len())
                .saturating_mul(std::mem::size_of::<PyObjectRef>() + 8),
        );
    }
    if let (Some(ta), Some(tb)) = (a.payload::<PyTuple>(), b.payload::<PyTuple>()) {
        return Some(
            ta.as_slice()
                .len()
                .saturating_add(tb.as_slice().len())
                .saturating_mul(std::mem::size_of::<PyObjectRef>() + 8),
        );
    }
    None
}

fn check_pow_bounds(
    a: &PyObjectRef,
    b: &PyObjectRef,
    budget: &Rc<RefCell<PythonBudgetState>>,
    vm: &PythonVm,
) -> PyResult<()> {
    if let (Some(base), Some(exp)) = (a.payload::<PyInt>(), b.payload::<PyInt>()) {
        let base_big = base.as_bigint();
        let exp_big = exp.as_bigint();
        if exp_big > &0u32.into() {
            let base_bits = usize::try_from(base_big.bits()).unwrap_or(usize::MAX);
            if base_bits > 1 {
                let exp_usize = usize::try_from(exp_big).unwrap_or(usize::MAX);
                let result_bits = base_bits.saturating_mul(exp_usize);
                if result_bits > MAX_BIGINT_BITS {
                    let limit = budget.borrow().max_memory_bytes;
                    let req = result_bits / 8;
                    budget.borrow_mut().exhausted_error = Some(BudgetExhaustion::Memory {
                        requested: req,
                        limit,
                    });
                    return Err(vm.new_exception_msg(
                        vm.ctx.exceptions.memory_error.to_owned(),
                        format!(
                            "integer exponentiation exceeds sandbox bit limit ({result_bits} > {MAX_BIGINT_BITS})"
                        ),
                    ));
                }
                budget
                    .borrow_mut()
                    .check_allocation(result_bits / 8 + 32, vm)?;
                budget
                    .borrow_mut()
                    .charge_steps((result_bits as u64 / 64).max(1), vm)?;
            }
        }
    }
    Ok(())
}

fn check_lshift_bounds(
    a: &PyObjectRef,
    b: &PyObjectRef,
    budget: &Rc<RefCell<PythonBudgetState>>,
    vm: &PythonVm,
) -> PyResult<()> {
    if let (Some(lhs), Some(shift)) = (a.payload::<PyInt>(), b.payload::<PyInt>()) {
        let shift_big = shift.as_bigint();
        if shift_big > &0u32.into() {
            let lhs_bits = usize::try_from(lhs.as_bigint().bits()).unwrap_or(usize::MAX);
            if lhs_bits > 0 {
                let shift_usize = usize::try_from(shift_big).unwrap_or(usize::MAX);
                let result_bits = lhs_bits.saturating_add(shift_usize);
                if result_bits > MAX_BIGINT_BITS {
                    let limit = budget.borrow().max_memory_bytes;
                    let req = result_bits / 8;
                    budget.borrow_mut().exhausted_error = Some(BudgetExhaustion::Memory {
                        requested: req,
                        limit,
                    });
                    return Err(vm.new_exception_msg(
                        vm.ctx.exceptions.memory_error.to_owned(),
                        format!(
                            "integer left shift exceeds sandbox bit limit ({result_bits} > {MAX_BIGINT_BITS})"
                        ),
                    ));
                }
                budget
                    .borrow_mut()
                    .check_allocation(result_bits / 8 + 32, vm)?;
            }
        }
    }
    Ok(())
}

// ---- Bytecode instrumentation (NO AST rewriting!) ----

#[derive(Clone, Copy)]
struct DecodedInstruction {
    orig_offset: usize,
    op: Instruction,
    arg: OpArg,
}

/// Instruments a compiled `RustPython` `CodeObject` (and all nested function/comprehension/class
/// code objects) with deterministic bytecode step counters at every basic-block boundary and
/// memory/CPU guards around potentially explosive binary operations (`*`, `+`, `**`, `<<`).
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
pub fn instrument_code_object(code: &mut CodeObject<ConstantData>) {
    // 1. Recursively instrument nested CodeObjects in constants.
    let mut constants = std::mem::take(&mut code.constants).into_vec();
    for constant in &mut constants {
        if let ConstantData::Code { code: nested } = constant {
            instrument_code_object(nested);
        }
    }

    // 2. Decode original instruction stream (consuming ExtendedArg prefixes).
    let mut decoded = Vec::new();
    let mut arg_state = OpArgState::default();
    let mut instr_start: Option<usize> = None;
    for (idx, &unit) in code.instructions.iter().enumerate() {
        if instr_start.is_none() {
            instr_start = Some(idx);
        }
        let (op, arg) = arg_state.get(unit);
        if op == Instruction::ExtendedArg {
            continue;
        }
        let orig_offset = instr_start.take().expect("instruction start");
        decoded.push(DecodedInstruction {
            orig_offset,
            op,
            arg,
        });
    }

    if decoded.is_empty() {
        code.constants = constants.into_boxed_slice();
        return;
    }

    // 3. Identify basic block starts (entry 0 + all jump targets + periodic cuts on long blocks).
    let raw_targets = code.label_targets();
    let mut block_starts: BTreeSet<usize> = BTreeSet::new();
    block_starts.insert(0);
    for Label(offset) in &raw_targets {
        block_starts.insert(*offset as usize);
    }

    // Build map orig_offset -> decoded index for fast lookup.
    let mut orig_to_decoded: FxHashMap<usize, usize> = FxHashMap::default();
    for (d_idx, ins) in decoded.iter().enumerate() {
        orig_to_decoded.insert(ins.orig_offset, d_idx);
    }

    let mut decoded_block_starts: BTreeSet<usize> = BTreeSet::new();
    decoded_block_starts.insert(0);
    for orig_off in &block_starts {
        if let Some(&d_idx) = orig_to_decoded.get(orig_off) {
            decoded_block_starts.insert(d_idx);
        }
    }

    // Split any overly long straight-line block so every step check runs within 64 instructions.
    let mut extra_splits = Vec::new();
    let mut run_len = 0usize;
    for d_idx in 0..decoded.len() {
        if decoded_block_starts.contains(&d_idx) {
            run_len = 0;
        } else if run_len >= MAX_STRAIGHT_LINE_BLOCK_LEN {
            extra_splits.push(d_idx);
            run_len = 0;
        }
        run_len += 1;
    }
    for split in extra_splits {
        decoded_block_starts.insert(split);
    }

    // Compute exact instruction count for each block start.
    let sorted_starts: Vec<usize> = decoded_block_starts.iter().copied().collect();
    let mut block_costs: FxHashMap<usize, u32> = FxHashMap::default();
    for window in sorted_starts.windows(2) {
        let start = window[0];
        let end = window[1];
        block_costs.insert(start, (end - start) as u32);
    }
    if let Some(&last_start) = sorted_starts.last() {
        block_costs.insert(last_start, (decoded.len() - last_start) as u32);
    }

    // 4. Intern helper names and integer cost constants into `names` and `constants`.
    let mut names = std::mem::take(&mut code.names).into_vec();
    let step_name_idx = intern_name(&mut names, INTERNAL_STEP_FN);
    let mul_name_idx = intern_name(&mut names, INTERNAL_MUL_FN);
    let imul_name_idx = intern_name(&mut names, INTERNAL_IMUL_FN);
    let add_name_idx = intern_name(&mut names, INTERNAL_ADD_FN);
    let iadd_name_idx = intern_name(&mut names, INTERNAL_IADD_FN);
    let pow_name_idx = intern_name(&mut names, INTERNAL_POW_FN);
    let inplace_pow_name_idx = intern_name(&mut names, INTERNAL_IPOW_FN);
    let lshift_name_idx = intern_name(&mut names, INTERNAL_LSHIFT_FN);
    let inplace_lshift_name_idx = intern_name(&mut names, INTERNAL_ILSHIFT_FN);

    let mut cost_const_indices: FxHashMap<u32, u32> = FxHashMap::default();
    for &cost in block_costs.values() {
        cost_const_indices
            .entry(cost)
            .or_insert_with(|| intern_int_const(&mut constants, cost));
    }

    // 5. Fixed-point emission resolving all jump labels accurately across ExtendedArg widths.
    let mut label_map: FxHashMap<usize, u32> = FxHashMap::default();
    for ins in &decoded {
        label_map.insert(ins.orig_offset, ins.orig_offset as u32);
    }

    let (final_instrs, final_locs) = loop {
        let mut out_instrs = Vec::with_capacity(decoded.len() * 2);
        let mut out_locs = Vec::with_capacity(decoded.len() * 2);
        let mut next_label_map: FxHashMap<usize, u32> = FxHashMap::default();

        for (d_idx, ins) in decoded.iter().enumerate() {
            let new_start = out_instrs.len() as u32;
            next_label_map.insert(ins.orig_offset, new_start);
            let loc = code.locations[ins.orig_offset];

            // Emit basic-block step charge prologue.
            if let Some(&cost) = block_costs.get(&d_idx) {
                let const_idx = cost_const_indices[&cost];
                emit_op(
                    &mut out_instrs,
                    &mut out_locs,
                    Instruction::LoadGlobal(Arg::marker()),
                    OpArg(step_name_idx),
                    loc,
                );
                emit_op(
                    &mut out_instrs,
                    &mut out_locs,
                    Instruction::LoadConst { idx: Arg::marker() },
                    OpArg(const_idx),
                    loc,
                );
                emit_op(
                    &mut out_instrs,
                    &mut out_locs,
                    Instruction::CallFunctionPositional {
                        nargs: Arg::marker(),
                    },
                    OpArg(1),
                    loc,
                );
                emit_op(
                    &mut out_instrs,
                    &mut out_locs,
                    Instruction::Pop,
                    OpArg::null(),
                    loc,
                );
            }

            // Intercept potentially explosive binary ops, otherwise emit original instruction
            // with remapped jump label if applicable.
            let guarded_helper = match ins.op {
                Instruction::BinaryOperation { op } => match op.get(ins.arg) {
                    BinaryOperator::Multiply => Some(mul_name_idx),
                    BinaryOperator::Add => Some(add_name_idx),
                    BinaryOperator::Power => Some(pow_name_idx),
                    BinaryOperator::Lshift => Some(lshift_name_idx),
                    _ => None,
                },
                Instruction::BinaryOperationInplace { op } => match op.get(ins.arg) {
                    BinaryOperator::Multiply => Some(imul_name_idx),
                    BinaryOperator::Add => Some(iadd_name_idx),
                    BinaryOperator::Power => Some(inplace_pow_name_idx),
                    BinaryOperator::Lshift => Some(inplace_lshift_name_idx),
                    _ => None,
                },
                _ => None,
            };

            if let Some(helper_idx) = guarded_helper {
                emit_op(
                    &mut out_instrs,
                    &mut out_locs,
                    Instruction::LoadGlobal(Arg::marker()),
                    OpArg(helper_idx),
                    loc,
                );
                emit_op(
                    &mut out_instrs,
                    &mut out_locs,
                    Instruction::Rotate3,
                    OpArg::null(),
                    loc,
                );
                emit_op(
                    &mut out_instrs,
                    &mut out_locs,
                    Instruction::CallFunctionPositional {
                        nargs: Arg::marker(),
                    },
                    OpArg(2),
                    loc,
                );
            } else {
                let remapped_arg = ins.op.label_arg().map_or(ins.arg, |label_arg| {
                    let old_target = label_arg.get(ins.arg).0 as usize;
                    let new_target = label_map.get(&old_target).copied().unwrap_or(0);
                    OpArg(Label(new_target).to_op_arg())
                });
                emit_op(&mut out_instrs, &mut out_locs, ins.op, remapped_arg, loc);
            }
        }

        if next_label_map == label_map {
            break (out_instrs, out_locs);
        }
        label_map = next_label_map;
    };

    code.instructions = final_instrs.into_boxed_slice();
    code.locations = final_locs.into_boxed_slice();
    code.constants = constants.into_boxed_slice();
    code.names = names.into_boxed_slice();
    code.max_stackdepth = code.max_stackdepth.saturating_add(4);
}

fn emit_op<L: Copy>(
    instrs: &mut Vec<CodeUnit>,
    locs: &mut Vec<L>,
    op: Instruction,
    arg: OpArg,
    loc: L,
) {
    let (exts, lo) = arg.split();
    for ext in exts {
        instrs.push(CodeUnit::new(Instruction::ExtendedArg, ext));
        locs.push(loc);
    }
    instrs.push(CodeUnit::new(op, lo));
    locs.push(loc);
}

#[allow(clippy::cast_possible_truncation)]
fn intern_name(names: &mut Vec<String>, target: &str) -> u32 {
    if let Some(pos) = names.iter().position(|n| n == target) {
        return pos as u32;
    }
    let idx = names.len() as u32;
    names.push(target.to_owned());
    idx
}

#[allow(clippy::cast_possible_truncation)]
fn intern_int_const(constants: &mut Vec<ConstantData>, value: u32) -> u32 {
    let target = ConstantData::Integer {
        value: value.into(),
    };
    if let Some(pos) = constants.iter().position(|c| *c == target) {
        return pos as u32;
    }
    let idx = constants.len() as u32;
    constants.push(target);
    idx
}

// ---- Sandboxed Python runtime ----

/// Sandboxed `RustPython` processor runtime with deterministic bytecode step metering,
/// bounded memory tracking, hardened builtins, and 1:1 WIT capability modules.
pub struct PythonProcessorRuntime {
    instance: ProcessorInstance,
    interpreter: PythonInterpreter,
    _scope: PythonScope,
    tick_function: PyObjectRef,
    host: Rc<RefCell<HostBridgeState>>,
    budget: Rc<RefCell<PythonBudgetState>>,
    breaker: CircuitBreaker,
    active: bool,
}

impl PythonProcessorRuntime {
    pub(crate) fn build(instance: ProcessorInstance) -> anyhow::Result<Self> {
        if instance.source.language != ScriptLanguage::Python {
            bail!("python processor builder received non-python source");
        }
        let source = std::str::from_utf8(&instance.source.source_code)
            .context("python source must be valid UTF-8")?;
        if instance.source.source_code.len() > instance.quota.max_memory_bytes {
            bail!("python source exceeds max configured size");
        }

        let mut settings = rustpython_vm::Settings::default();
        settings.install_signal_handlers = false;
        let interpreter = PythonInterpreter::without_stdlib(settings);

        let host = Rc::new(RefCell::new(HostBridgeState::for_instance(&instance)));
        let budget = Rc::new(RefCell::new(PythonBudgetState::new(
            instance.quota.max_memory_bytes,
        )));

        let source_path = format!("<processor:{}>", instance.id.0);
        let mut code = rustpython_compiler::compile(
            source,
            PythonCompileMode::Exec,
            source_path,
            PythonCompileOpts::default(),
        )
        .map_err(|error| anyhow!("compile python source: {error}"))?;
        instrument_code_object(&mut code);

        let init_budget = instance.quota.fuel_per_tick;
        let max_mem = instance.quota.max_memory_bytes;

        let scope_and_tick = interpreter.enter(|vm| {
            vm.recursion_limit.set(MAX_PYTHON_RECURSION_DEPTH);
            let scope = vm.new_scope_with_builtins();
            let record_ctor = build_record_constructor(vm)?;
            let capability_modules =
                install_python_capability_modules(vm, &scope, &host, &record_ctor)?;
            harden_builtins_and_imports(vm, &budget, capability_modules)?;

            // Enforce deterministic step & memory limits during top-level module load!
            budget.borrow_mut().set_root_globals(scope.globals.clone());
            budget.borrow_mut().arm(init_budget, max_mem);

            vm.run_code_obj(vm.ctx.new_code(code), scope.clone())?;
            budget.borrow_mut().audit_live_memory(vm)?;

            let tick_function = scope.globals.get_item_opt("tick", vm)?.ok_or_else(|| {
                vm.new_name_error(
                    "script must define tick()".to_owned(),
                    vm.ctx.new_str("tick"),
                )
            })?;
            if !tick_function.is_callable() {
                return Err(vm.new_type_error("tick must be callable".to_owned()));
            }
            Ok::<_, PyBaseExceptionRef>((scope, tick_function))
        });

        let (scope, tick_function) = scope_and_tick
            .map_err(|error| anyhow!(format_python_exception_inner(&interpreter, &error)))?;

        Ok(Self {
            instance,
            interpreter,
            _scope: scope,
            tick_function,
            host,
            budget,
            breaker: CircuitBreaker::default(),
            active: false,
        })
    }

    pub const fn is_active(&self) -> bool {
        self.active
    }

    pub fn set_active(&mut self, active: bool) {
        if active {
            self.breaker.reset();
        }
        self.active = active;
    }

    pub fn tick(
        &mut self,
        budget: ScriptRuntimeBudget,
        context: &ScriptTickContext,
    ) -> ScriptTickResult {
        self.host.borrow_mut().prepare_tick(context);
        if budget.granted_fuel_per_tick == 0 {
            return ScriptTickResult::Output(self.host.borrow_mut().commit_output());
        }
        self.budget.borrow_mut().arm(
            budget.granted_fuel_per_tick,
            self.instance.quota.max_memory_bytes,
        );

        let result = self.interpreter.enter(|vm| {
            self.tick_function.call((), vm)?;
            self.budget.borrow_mut().audit_live_memory(vm)?;
            Ok(())
        });

        match result {
            Ok(()) => ScriptTickResult::Output(self.host.borrow_mut().commit_output()),
            Err(error) => {
                let (trap_count, tripped) = self.breaker.record_trap(context.tick);
                if tripped {
                    self.active = false;
                }
                let formatted = self
                    .interpreter
                    .enter(|vm| format_python_exception(vm, &error));
                ScriptTickResult::Trap(
                    self.host
                        .borrow_mut()
                        .abort_tick(formatted, trap_count, tripped),
                )
            }
        }
    }
}

/// Builds a lightweight immutable-style record class so WIT records (`orbit.current()`,
/// `sensor.gps()`, `sensor.velocity()`, `sensor.radar()`, `sensor.creatures()`, `orbit.hohmann()`)
/// support clean attribute access (`elements.apoapsis_m`, `pos.x`, etc.).
fn build_record_constructor(vm: &PythonVm) -> PyResult<PyObjectRef> {
    let source = r#"
class _CosmosRecord:
    def __init__(self, fields):
        for k, v in fields.items():
            object.__setattr__(self, k, v)
    def __repr__(self):
        parts = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"Record({parts})"
    def __eq__(self, other):
        if isinstance(other, _CosmosRecord):
            return self.__dict__ == other.__dict__
        return False
"#;
    let scope = vm.new_scope_with_builtins();
    let code = rustpython_compiler::compile(
        source,
        PythonCompileMode::Exec,
        "<cosmos-record>".to_owned(),
        PythonCompileOpts::default(),
    )
    .map_err(|error| vm.new_runtime_error(format!("compile internal record helper: {error}")))?;
    vm.run_code_obj(vm.ctx.new_code(code), scope.clone())?;
    scope.globals.get_item("_CosmosRecord", vm)
}

fn make_record(
    vm: &PythonVm,
    record_ctor: &PyObjectRef,
    fields: &[(&str, PyObjectRef)],
) -> PyResult<PyObjectRef> {
    let dict = vm.ctx.new_dict();
    for (k, v) in fields {
        dict.set_item(*k, v.clone(), vm)?;
    }
    record_ctor.call((dict,), vm)
}

fn make_vec3_record(
    vm: &PythonVm,
    record_ctor: &PyObjectRef,
    v: ScriptVec3,
) -> PyResult<PyObjectRef> {
    make_record(
        vm,
        record_ctor,
        &[
            ("x", vm.ctx.new_float(f64::from(v.x)).into()),
            ("y", vm.ctx.new_float(f64::from(v.y)).into()),
            ("z", vm.ctx.new_float(f64::from(v.z)).into()),
        ],
    )
}

fn make_orbit_elements_record(
    vm: &PythonVm,
    record_ctor: &PyObjectRef,
    el: OrbitElements,
) -> PyResult<PyObjectRef> {
    make_record(
        vm,
        record_ctor,
        &[
            (
                "semi_major_axis_m",
                vm.ctx.new_float(el.semi_major_axis_m).into(),
            ),
            ("eccentricity", vm.ctx.new_float(el.eccentricity).into()),
            (
                "inclination_rad",
                vm.ctx.new_float(el.inclination_rad).into(),
            ),
            ("periapsis_m", vm.ctx.new_float(el.periapsis_m).into()),
            ("apoapsis_m", vm.ctx.new_float(el.apoapsis_m).into()),
        ],
    )
}

fn make_hohmann_record(
    vm: &PythonVm,
    record_ctor: &PyObjectRef,
    plan: HohmannPlan,
) -> PyResult<PyObjectRef> {
    make_record(
        vm,
        record_ctor,
        &[
            ("burn1_dv", vm.ctx.new_float(plan.burn1_dv).into()),
            ("burn2_dv", vm.ctx.new_float(plan.burn2_dv).into()),
            (
                "transfer_time_s",
                vm.ctx.new_float(plan.transfer_time_s).into(),
            ),
        ],
    )
}

fn make_radar_contact_record(
    vm: &PythonVm,
    record_ctor: &PyObjectRef,
    contact: RadarContact,
) -> PyResult<PyObjectRef> {
    let pos = make_vec3_record(vm, record_ctor, contact.pos)?;
    let vel = make_vec3_record(vm, record_ctor, contact.velocity)?;
    make_record(
        vm,
        record_ctor,
        &[
            ("id", vm.ctx.new_int(contact.id).into()),
            ("pos", pos),
            ("velocity", vel),
        ],
    )
}

fn make_creature_info_record(
    vm: &PythonVm,
    record_ctor: &PyObjectRef,
    info: CreatureInfo,
) -> PyResult<PyObjectRef> {
    let pos = make_vec3_record(vm, record_ctor, info.pos)?;
    make_record(
        vm,
        record_ctor,
        &[
            ("id", vm.ctx.new_int(info.id).into()),
            ("species", vm.ctx.new_str(info.species).into()),
            ("pos", pos),
            ("health", vm.ctx.new_float(f64::from(info.health)).into()),
        ],
    )
}

/// Registers every Python host module directly from the canonical [`WIT_CAPABILITIES`] table,
/// installing each module into both `sys.modules` (for `import sensor`) and `scope.globals`.
fn install_python_capability_modules(
    vm: &PythonVm,
    scope: &PythonScope,
    host: &Rc<RefCell<HostBridgeState>>,
    record_ctor: &PyObjectRef,
) -> PyResult<FxHashMap<String, PyObjectRef>> {
    let mut modules: FxHashMap<String, PyObjectRef> = FxHashMap::default();
    let sys_modules = vm.sys_module.get_attr("modules", vm)?;
    // Strip all preloaded internal modules (sys, builtins, _io, posix, signal, ...) so
    // `import sys` / `import builtins` cannot bypass the allowlist via the sys.modules fast path.
    if let Ok(dict) = sys_modules.clone().downcast::<PyDict>() {
        dict.clear();
    }

    for &module_name in PYTHON_CAPABILITY_MODULES {
        let module = vm.new_module(module_name, vm.ctx.new_dict(), None);
        let module_obj: PyObjectRef = module.into();
        sys_modules.set_item(module_name, module_obj.clone(), vm)?;
        scope
            .globals
            .set_item(module_name, module_obj.clone(), vm)?;
        modules.insert(module_name.to_owned(), module_obj);
    }

    for cap in WIT_CAPABILITIES {
        let func = build_capability_function(
            vm,
            cap.python_module,
            cap.python_function,
            Rc::clone(host),
            record_ctor.clone(),
        )?;
        let module = modules
            .get(cap.python_module)
            .ok_or_else(|| vm.new_runtime_error(format!("missing module {}", cap.python_module)))?;
        module.set_attr(cap.python_function, func, vm)?;
    }

    Ok(modules)
}

#[allow(clippy::too_many_lines)]
fn build_capability_function(
    vm: &PythonVm,
    module: &'static str,
    function: &'static str,
    host: Rc<RefCell<HostBridgeState>>,
    record_ctor: PyObjectRef,
) -> PyResult<PyObjectRef> {
    let obj: PyObjectRef = match (module, function) {
        // ---- sensor ----
        ("sensor", "distance") => vm
            .new_function("distance", move || -> f32 { host.borrow().sensor_distance() })
            .into(),
        ("sensor", "gps") => vm
            .new_function("gps", move |vm: &PythonVm| -> PyResult<PyObjectRef> {
                let pos = host.borrow().sensor_gps();
                make_record(
                    vm,
                    &record_ctor,
                    &[
                        ("x", vm.ctx.new_int(pos.x).into()),
                        ("y", vm.ctx.new_int(pos.y).into()),
                        ("z", vm.ctx.new_int(pos.z).into()),
                    ],
                )
            })
            .into(),
        ("sensor", "velocity") => vm
            .new_function("velocity", move |vm: &PythonVm| -> PyResult<PyObjectRef> {
                let v = host.borrow().sensor_velocity();
                make_vec3_record(vm, &record_ctor, v)
            })
            .into(),
        ("sensor", "temperature") => vm
            .new_function("temperature", move || -> f32 {
                host.borrow().sensor_temperature()
            })
            .into(),
        ("sensor", "pressure") => vm
            .new_function("pressure", move || -> f32 {
                host.borrow().sensor_pressure()
            })
            .into(),
        ("sensor", "voxel") => vm
            .new_function(
                "voxel",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<u16> {
                    let dx = checked_i16_arg(dx, "sensor.voxel")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "sensor.voxel")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "sensor.voxel")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .sensor_voxel(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("sensor", "radar") => vm
            .new_function(
                "radar",
                move |range_m: f32, vm: &PythonVm| -> PyResult<PyObjectRef> {
                    let contacts = host
                        .borrow()
                        .sensor_radar(range_m)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))?;
                    let py_items = contacts
                        .into_iter()
                        .map(|c| make_radar_contact_record(vm, &record_ctor, c))
                        .collect::<PyResult<Vec<_>>>()?;
                    Ok(vm.ctx.new_list(py_items).into())
                },
            )
            .into(),
        ("sensor", "creatures") => vm
            .new_function(
                "creatures",
                move |range_m: f32, vm: &PythonVm| -> PyResult<PyObjectRef> {
                    let samples = host
                        .borrow()
                        .sensor_creatures(range_m)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))?;
                    let py_items = samples
                        .into_iter()
                        .map(|c| make_creature_info_record(vm, &record_ctor, c))
                        .collect::<PyResult<Vec<_>>>()?;
                    Ok(vm.ctx.new_list(py_items).into())
                },
            )
            .into(),

        // ---- actuator ----
        ("actuator", "motor_set_angular_velocity") => vm
            .new_function(
                "motor_set_angular_velocity",
                move |dx: i64, dy: i64, dz: i64, rad_per_s: f32, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "actuator.motor_set_angular_velocity")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "actuator.motor_set_angular_velocity")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "actuator.motor_set_angular_velocity")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .actuator_motor_set_angular_velocity(dx, dy, dz, rad_per_s)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("actuator", "piston_set_target") => vm
            .new_function(
                "piston_set_target",
                move |dx: i64, dy: i64, dz: i64, extension_m: f32, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "actuator.piston_set_target")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "actuator.piston_set_target")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "actuator.piston_set_target")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .actuator_piston_set_target(dx, dy, dz, extension_m)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("actuator", "hinge_set_angle") => vm
            .new_function(
                "hinge_set_angle",
                move |dx: i64, dy: i64, dz: i64, angle_rad: f32, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "actuator.hinge_set_angle")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "actuator.hinge_set_angle")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "actuator.hinge_set_angle")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .actuator_hinge_set_angle(dx, dy, dz, angle_rad)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("actuator", "thruster_set_power") => vm
            .new_function(
                "thruster_set_power",
                move |fraction: f32, vm: &PythonVm| -> PyResult<()> {
                    host.borrow_mut()
                        .actuator_thruster_set_power(fraction)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("actuator", "weapon_fire") => vm
            .new_function("weapon_fire", move || {
                host.borrow_mut().actuator_weapon_fire();
            })
            .into(),
        ("actuator", "weapon_target_nearest_creature") => vm
            .new_function(
                "weapon_target_nearest_creature",
                move |range_m: f32, vm: &PythonVm| -> PyResult<()> {
                    host.borrow_mut()
                        .actuator_weapon_target_nearest_creature(range_m)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("actuator", "weapon_target_creature") => vm
            .new_function(
                "weapon_target_creature",
                move |creature_id: u64, vm: &PythonVm| -> PyResult<()> {
                    host.borrow_mut()
                        .actuator_weapon_target_creature(creature_id)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("actuator", "builder_place") => vm
            .new_function(
                "builder_place",
                move |dx: i64, dy: i64, dz: i64, material_id: u16, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "actuator.builder_place")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "actuator.builder_place")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "actuator.builder_place")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .actuator_builder_place(dx, dy, dz, material_id)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("actuator", "builder_remove") => vm
            .new_function(
                "builder_remove",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "actuator.builder_remove")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "actuator.builder_remove")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "actuator.builder_remove")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .actuator_builder_remove(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),

        // ---- radio ----
        ("radio", "send") => vm
            .new_function("send", move |channel: u8, payload: ArgBytesLike| {
                let bytes = payload.with_ref(<[u8]>::to_vec);
                host.borrow_mut().radio_send(channel, bytes);
            })
            .into(),
        ("radio", "recv") => vm
            .new_function(
                "recv",
                move |channel: u8, vm: &PythonVm| -> PyObjectRef {
                    host.borrow_mut().radio_recv(channel).map_or_else(
                        || vm.ctx.none(),
                        |bytes| vm.ctx.new_bytes(bytes).into(),
                    )
                },
            )
            .into(),

        // ---- disk ----
        ("disk", "read") => vm
            .new_function("read", move |addr: u32, vm: &PythonVm| -> PyObjectRef {
                let data = host.borrow().disk_read(addr);
                vm.ctx.new_bytes(data).into()
            })
            .into(),
        ("disk", "write") => vm
            .new_function("write", move |addr: u32, data: ArgBytesLike| {
                let bytes = data.with_ref(<[u8]>::to_vec);
                host.borrow_mut().disk_write(addr, bytes);
            })
            .into(),

        // ---- system ----
        ("system", "tick") => vm
            .new_function("tick", move || -> u64 { host.borrow().system_tick() })
            .into(),
        ("system", "self_id") => vm
            .new_function("self_id", move || -> u64 { host.borrow().system_self_id() })
            .into(),
        ("system", "log") => vm
            .new_function(
                "log",
                move |level: String, message: String, vm: &PythonVm| -> PyResult<()> {
                    let level = ScriptLogLevel::parse(&level).ok_or_else(|| {
                        vm.new_value_error(format!(
                            "system.log invalid log level '{level}' (expected trace|debug|info|warn|error)"
                        ))
                    })?;
                    host.borrow_mut().system_log(level, message);
                    Ok(())
                },
            )
            .into(),

        // ---- display ----
        ("display", "print") => vm
            .new_function("print", move |message: String| {
                host.borrow_mut().display_print(message);
            })
            .into(),
        ("display", "clear") => vm
            .new_function("clear", move || {
                host.borrow_mut().display_clear();
            })
            .into(),
        ("display", "pixel") => vm
            .new_function("pixel", move |x: u32, y: u32, rgba: u32| {
                host.borrow_mut().display_pixel(x, y, rgba);
            })
            .into(),

        // ---- agri ----
        ("agri", "soil_moisture") => vm
            .new_function(
                "soil_moisture",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<f32> {
                    let dx = checked_i16_arg(dx, "agri.soil_moisture")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "agri.soil_moisture")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "agri.soil_moisture")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .agri_soil_moisture(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("agri", "soil_nutrient") => vm
            .new_function(
                "soil_nutrient",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<f32> {
                    let dx = checked_i16_arg(dx, "agri.soil_nutrient")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "agri.soil_nutrient")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "agri.soil_nutrient")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .agri_soil_nutrient(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("agri", "crop_stage") => vm
            .new_function(
                "crop_stage",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<u8> {
                    let dx = checked_i16_arg(dx, "agri.crop_stage")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "agri.crop_stage")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "agri.crop_stage")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .agri_crop_stage(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("agri", "crop_harvestable") => vm
            .new_function(
                "crop_harvestable",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<bool> {
                    let dx = checked_i16_arg(dx, "agri.crop_harvestable")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "agri.crop_harvestable")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "agri.crop_harvestable")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .agri_crop_harvestable(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("agri", "harvest") => vm
            .new_function(
                "harvest",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "agri.harvest")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "agri.harvest")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "agri.harvest")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .agri_harvest(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("agri", "plant") => vm
            .new_function(
                "plant",
                move |dx: i64, dy: i64, dz: i64, seed_id: u16, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "agri.plant")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "agri.plant")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "agri.plant")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .agri_plant(dx, dy, dz, seed_id)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("agri", "fertilize") => vm
            .new_function(
                "fertilize",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "agri.fertilize")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "agri.fertilize")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "agri.fertilize")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .agri_fertilize(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),

        // ---- signal_io ----
        ("signal_io", "read") => vm
            .new_function(
                "read",
                move |dx: i64, dy: i64, dz: i64, channel: u8, vm: &PythonVm| -> PyResult<u8> {
                    let dx = checked_i16_arg(dx, "signal_io.read")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "signal_io.read")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "signal_io.read")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .signal_io_read(dx, dy, dz, channel)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("signal_io", "write") => vm
            .new_function(
                "write",
                move |dx: i64,
                      dy: i64,
                      dz: i64,
                      channel: u8,
                      value: u8,
                      vm: &PythonVm|
                      -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "signal_io.write")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "signal_io.write")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "signal_io.write")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .signal_io_write(dx, dy, dz, channel, value)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),

        // ---- logistics_io ----
        ("logistics_io", "container_list") => vm
            .new_function(
                "container_list",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<PyObjectRef> {
                    let dx = checked_i16_arg(dx, "logistics_io.container_list")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "logistics_io.container_list")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "logistics_io.container_list")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let items = host
                        .borrow()
                        .logistics_container_list(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))?;
                    let tuples = items
                        .into_iter()
                        .map(|(mat, cnt)| vm.new_tuple((mat, cnt)).into())
                        .collect::<Vec<PyObjectRef>>();
                    Ok(vm.ctx.new_list(tuples).into())
                },
            )
            .into(),
        ("logistics_io", "container_insert") => vm
            .new_function(
                "container_insert",
                move |dx: i64,
                      dy: i64,
                      dz: i64,
                      material_id: u16,
                      count: u16,
                      vm: &PythonVm|
                      -> PyResult<u16> {
                    let dx = checked_i16_arg(dx, "logistics_io.container_insert")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "logistics_io.container_insert")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "logistics_io.container_insert")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .logistics_container_insert(dx, dy, dz, material_id, count)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("logistics_io", "container_extract") => vm
            .new_function(
                "container_extract",
                move |dx: i64,
                      dy: i64,
                      dz: i64,
                      material_id: u16,
                      count: u16,
                      vm: &PythonVm|
                      -> PyResult<u16> {
                    let dx = checked_i16_arg(dx, "logistics_io.container_extract")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "logistics_io.container_extract")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "logistics_io.container_extract")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .logistics_container_extract(dx, dy, dz, material_id, count)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("logistics_io", "belt_speed") => vm
            .new_function(
                "belt_speed",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<f32> {
                    let dx = checked_i16_arg(dx, "logistics_io.belt_speed")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "logistics_io.belt_speed")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "logistics_io.belt_speed")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .logistics_belt_speed(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("logistics_io", "sorter_set_filter") => vm
            .new_function(
                "sorter_set_filter",
                move |dx: i64, dy: i64, dz: i64, material_id: u16, vm: &PythonVm| -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "logistics_io.sorter_set_filter")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "logistics_io.sorter_set_filter")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "logistics_io.sorter_set_filter")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .logistics_sorter_set_filter(dx, dy, dz, material_id)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),

        // ---- machine_io ----
        ("machine_io", "status") => vm
            .new_function(
                "status",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<String> {
                    let dx = checked_i16_arg(dx, "machine_io.status")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "machine_io.status")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "machine_io.status")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .machine_io_status(dx, dy, dz)
                        .map(|s| s.as_str().to_owned())
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("machine_io", "progress") => vm
            .new_function(
                "progress",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<f32> {
                    let dx = checked_i16_arg(dx, "machine_io.progress")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "machine_io.progress")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "machine_io.progress")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .machine_io_progress(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("machine_io", "set_recipe") => vm
            .new_function(
                "set_recipe",
                move |dx: i64,
                      dy: i64,
                      dz: i64,
                      recipe_name: String,
                      vm: &PythonVm|
                      -> PyResult<()> {
                    let dx = checked_i16_arg(dx, "machine_io.set_recipe")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "machine_io.set_recipe")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "machine_io.set_recipe")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow_mut()
                        .machine_io_set_recipe(dx, dy, dz, recipe_name)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),

        // ---- power_io ----
        ("power_io", "supply") => vm
            .new_function(
                "supply",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<f32> {
                    let dx = checked_i16_arg(dx, "power_io.supply")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "power_io.supply")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "power_io.supply")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .power_io_supply(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("power_io", "demand") => vm
            .new_function(
                "demand",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<f32> {
                    let dx = checked_i16_arg(dx, "power_io.demand")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "power_io.demand")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "power_io.demand")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .power_io_demand(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),
        ("power_io", "satisfaction") => vm
            .new_function(
                "satisfaction",
                move |dx: i64, dy: i64, dz: i64, vm: &PythonVm| -> PyResult<f32> {
                    let dx = checked_i16_arg(dx, "power_io.satisfaction")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dy = checked_i16_arg(dy, "power_io.satisfaction")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    let dz = checked_i16_arg(dz, "power_io.satisfaction")
                        .map_err(|e| vm.new_value_error(e.to_string()))?;
                    host.borrow()
                        .power_io_satisfaction(dx, dy, dz)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))
                },
            )
            .into(),

        // ---- orbit ----
        ("orbit", "current") => vm
            .new_function("current", move |vm: &PythonVm| -> PyResult<PyObjectRef> {
                let elements = host
                    .borrow()
                    .orbit_current()
                    .map_err(|e| vm.new_runtime_error(e.to_string()))?;
                make_orbit_elements_record(vm, &record_ctor, elements)
            })
            .into(),
        ("orbit", "hohmann") => vm
            .new_function(
                "hohmann",
                move |target_altitude_m: f64, vm: &PythonVm| -> PyResult<PyObjectRef> {
                    let plan = host
                        .borrow()
                        .orbit_hohmann(target_altitude_m)
                        .map_err(|e| vm.new_runtime_error(e.to_string()))?;
                    make_hohmann_record(vm, &record_ctor, plan)
                },
            )
            .into(),
        ("orbit", "circularize") => vm
            .new_function("circularize", move |vm: &PythonVm| -> PyResult<f64> {
                host.borrow()
                    .orbit_circularize()
                    .map_err(|e| vm.new_runtime_error(e.to_string()))
            })
            .into(),

        // ---- random ----
        ("random", "next_u64") => vm
            .new_function("next_u64", move || -> u64 {
                host.borrow_mut().random_next_u64()
            })
            .into(),
        ("random", "next_f32") => vm
            .new_function("next_f32", move || -> f32 {
                host.borrow_mut().random_next_f32()
            })
            .into(),

        _ => {
            return Err(vm.new_runtime_error(format!(
                "unregistered capability in WIT_CAPABILITIES: {module}.{function}"
            )));
        }
    };
    Ok(obj)
}

/// Removes dangerous builtins, installs the strict capability-module allowlist importer,
/// injects bytecode metering/guard hooks, and wraps allocation/iteration builtins.
#[allow(clippy::too_many_lines)]
fn harden_builtins_and_imports(
    vm: &PythonVm,
    budget: &Rc<RefCell<PythonBudgetState>>,
    capability_modules: FxHashMap<String, PyObjectRef>,
) -> PyResult<()> {
    let builtins = vm.builtins.dict();

    // 1. Remove dangerous builtins (eval, exec, compile, open, input, globals, ...).
    for &name in FORBIDDEN_BUILTINS {
        let _ = builtins.del_item(name, vm);
    }

    // 2. Replace `__import__` with a strict allowlist restricted to the 13 WIT capability modules.
    let allowlist_import = vm.new_function("__import__", {
        let modules = capability_modules;
        move |name: PyStrRef,
              _globals: OptionalArg<PyObjectRef>,
              _locals: OptionalArg<PyObjectRef>,
              _fromlist: OptionalArg<PyObjectRef>,
              level: OptionalArg<i64>,
              vm: &PythonVm|
              -> PyResult<PyObjectRef> {
            if level.unwrap_or(0) != 0 {
                return Err(vm.new_import_error(
                    "relative imports are not allowed in cosmos script sandbox".to_owned(),
                    name,
                ));
            }
            if let Some(module) = modules.get(name.as_str()) {
                return Ok(module.clone());
            }
            Err(vm.new_import_error(
                format!("module '{name}' is not allowed in cosmos script sandbox"),
                name,
            ))
        }
    });
    builtins.set_item("__import__", allowlist_import.into(), vm)?;

    // 3. Inject internal bytecode step counter & binary-op guards (non-identifier `$` prefix).
    builtins.set_item(
        INTERNAL_STEP_FN,
        vm.new_function(INTERNAL_STEP_FN, {
            let budget = Rc::clone(budget);
            move |steps: u64, vm: &PythonVm| -> PyResult<()> {
                budget.borrow_mut().charge_steps(steps, vm)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_MUL_FN,
        vm.new_function(INTERNAL_MUL_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                if let Some(bytes) = estimate_mul_allocation(&a, &b) {
                    budget.borrow_mut().check_allocation(bytes, vm)?;
                    budget
                        .borrow_mut()
                        .charge_steps((bytes as u64 / 64).max(1), vm)?;
                }
                vm._mul(&a, &b)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_IMUL_FN,
        vm.new_function(INTERNAL_IMUL_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                if let Some(bytes) = estimate_mul_allocation(&a, &b) {
                    budget.borrow_mut().check_allocation(bytes, vm)?;
                    budget
                        .borrow_mut()
                        .charge_steps((bytes as u64 / 64).max(1), vm)?;
                }
                vm._imul(&a, &b)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_ADD_FN,
        vm.new_function(INTERNAL_ADD_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                if let Some(bytes) = estimate_add_allocation(&a, &b) {
                    budget.borrow_mut().check_allocation(bytes, vm)?;
                }
                vm._add(&a, &b)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_IADD_FN,
        vm.new_function(INTERNAL_IADD_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                if let Some(bytes) = estimate_add_allocation(&a, &b) {
                    budget.borrow_mut().check_allocation(bytes, vm)?;
                }
                vm._iadd(&a, &b)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_POW_FN,
        vm.new_function(INTERNAL_POW_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                check_pow_bounds(&a, &b, &budget, vm)?;
                vm._pow(&a, &b, vm.ctx.none.as_object())
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_IPOW_FN,
        vm.new_function(INTERNAL_IPOW_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                check_pow_bounds(&a, &b, &budget, vm)?;
                vm._ipow(&a, &b, vm.ctx.none.as_object())
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_LSHIFT_FN,
        vm.new_function(INTERNAL_LSHIFT_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                check_lshift_bounds(&a, &b, &budget, vm)?;
                vm._lshift(&a, &b)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        INTERNAL_ILSHIFT_FN,
        vm.new_function(INTERNAL_ILSHIFT_FN, {
            let budget = Rc::clone(budget);
            move |a: PyObjectRef, b: PyObjectRef, vm: &PythonVm| -> PyResult {
                check_lshift_bounds(&a, &b, &budget, vm)?;
                vm._ilshift(&a, &b)
            }
        })
        .into(),
        vm,
    )?;

    // 4. Wrap memory-allocating and bulk-iterating builtins so single calls like
    //    `bytes(10**8)`, `bytearray(10**8)`, `list(range(10**8))`, `sum(range(10**8))`
    //    cannot bypass step/memory limits.
    let orig_bytes = builtins.get_item("bytes", vm)?;
    builtins.set_item(
        "bytes",
        vm.new_function("bytes", {
            let budget = Rc::clone(budget);
            move |args: FuncArgs, vm: &PythonVm| -> PyResult {
                guard_bytes_constructor(&args, &budget, vm)?;
                orig_bytes.call(args, vm)
            }
        })
        .into(),
        vm,
    )?;

    let orig_bytearray = builtins.get_item("bytearray", vm)?;
    builtins.set_item(
        "bytearray",
        vm.new_function("bytearray", {
            let budget = Rc::clone(budget);
            move |args: FuncArgs, vm: &PythonVm| -> PyResult {
                guard_bytes_constructor(&args, &budget, vm)?;
                orig_bytearray.call(args, vm)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        "list",
        vm.new_function("list", {
            let budget = Rc::clone(budget);
            move |iterable: OptionalArg<ArgIterable>, vm: &PythonVm| -> PyResult<PyObjectRef> {
                let Some(iterable) = iterable.into_option() else {
                    return Ok(vm.ctx.new_list(Vec::new()).into());
                };
                let items = collect_metered_iterable(&iterable, &budget, vm)?;
                Ok(vm.ctx.new_list(items).into())
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        "tuple",
        vm.new_function("tuple", {
            let budget = Rc::clone(budget);
            move |iterable: OptionalArg<ArgIterable>, vm: &PythonVm| -> PyResult<PyObjectRef> {
                let Some(iterable) = iterable.into_option() else {
                    return Ok(vm.ctx.empty_tuple.clone().into());
                };
                let items = collect_metered_iterable(&iterable, &budget, vm)?;
                Ok(vm.ctx.new_tuple(items).into())
            }
        })
        .into(),
        vm,
    )?;

    let orig_set = builtins.get_item("set", vm)?;
    builtins.set_item(
        "set",
        vm.new_function("set", {
            let budget = Rc::clone(budget);
            move |iterable: OptionalArg<ArgIterable>, vm: &PythonVm| -> PyResult {
                let Some(iterable) = iterable.into_option() else {
                    return orig_set.call((), vm);
                };
                let items = collect_metered_iterable(&iterable, &budget, vm)?;
                orig_set.call((vm.ctx.new_list(items),), vm)
            }
        })
        .into(),
        vm,
    )?;

    let orig_sum = builtins.get_item("sum", vm)?;
    builtins.set_item(
        "sum",
        vm.new_function("sum", {
            let budget = Rc::clone(budget);
            move |iterable: ArgIterable,
                  start: OptionalArg<PyObjectRef>,
                  vm: &PythonVm|
                  -> PyResult {
                let items = collect_metered_iterable(&iterable, &budget, vm)?;
                let list: PyObjectRef = vm.ctx.new_list(items).into();
                match start.into_option() {
                    Some(start) => orig_sum.call((list, start), vm),
                    None => orig_sum.call((list,), vm),
                }
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        "all",
        vm.new_function("all", {
            let budget = Rc::clone(budget);
            move |iterable: ArgIterable, vm: &PythonVm| -> PyResult<bool> {
                for item in iterable.iter(vm)? {
                    budget.borrow_mut().charge_steps(1, vm)?;
                    if !item?.try_to_bool(vm)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        })
        .into(),
        vm,
    )?;

    builtins.set_item(
        "any",
        vm.new_function("any", {
            let budget = Rc::clone(budget);
            move |iterable: ArgIterable, vm: &PythonVm| -> PyResult<bool> {
                for item in iterable.iter(vm)? {
                    budget.borrow_mut().charge_steps(1, vm)?;
                    if item?.try_to_bool(vm)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        })
        .into(),
        vm,
    )?;

    let orig_sorted = builtins.get_item("sorted", vm)?;
    builtins.set_item(
        "sorted",
        vm.new_function("sorted", {
            let budget = Rc::clone(budget);
            move |mut args: FuncArgs, vm: &PythonVm| -> PyResult {
                if let Some(first) = args.args.first().cloned() {
                    let iterable = ArgIterable::try_from_object(vm, first)?;
                    let items = collect_metered_iterable(&iterable, &budget, vm)?;
                    args.args[0] = vm.ctx.new_list(items).into();
                }
                orig_sorted.call(args, vm)
            }
        })
        .into(),
        vm,
    )?;

    let orig_min = builtins.get_item("min", vm)?;
    builtins.set_item(
        "min",
        vm.new_function("min", {
            let budget = Rc::clone(budget);
            move |mut args: FuncArgs, vm: &PythonVm| -> PyResult {
                if args.args.len() == 1 {
                    let iterable = ArgIterable::try_from_object(vm, args.args[0].clone())?;
                    let items = collect_metered_iterable(&iterable, &budget, vm)?;
                    args.args[0] = vm.ctx.new_list(items).into();
                }
                orig_min.call(args, vm)
            }
        })
        .into(),
        vm,
    )?;

    let orig_max = builtins.get_item("max", vm)?;
    builtins.set_item(
        "max",
        vm.new_function("max", {
            let budget = Rc::clone(budget);
            move |mut args: FuncArgs, vm: &PythonVm| -> PyResult {
                if args.args.len() == 1 {
                    let iterable = ArgIterable::try_from_object(vm, args.args[0].clone())?;
                    let items = collect_metered_iterable(&iterable, &budget, vm)?;
                    args.args[0] = vm.ctx.new_list(items).into();
                }
                orig_max.call(args, vm)
            }
        })
        .into(),
        vm,
    )?;

    let orig_pow = builtins.get_item("pow", vm)?;
    builtins.set_item(
        "pow",
        vm.new_function("pow", {
            let budget = Rc::clone(budget);
            move |args: FuncArgs, vm: &PythonVm| -> PyResult {
                if args.args.len() == 2 && args.kwargs.is_empty() {
                    check_pow_bounds(&args.args[0], &args.args[1], &budget, vm)?;
                }
                orig_pow.call(args, vm)
            }
        })
        .into(),
        vm,
    )?;

    Ok(())
}

fn guard_bytes_constructor(
    args: &FuncArgs,
    budget: &Rc<RefCell<PythonBudgetState>>,
    vm: &PythonVm,
) -> PyResult<()> {
    if let Some(first) = args.args.first() {
        if let Some(int_arg) = first.payload::<PyInt>() {
            if let Some(size) = positive_usize(int_arg) {
                budget.borrow_mut().check_allocation(size, vm)?;
                budget
                    .borrow_mut()
                    .charge_steps((size as u64 / 64).max(1), vm)?;
            }
        } else if let Some(s) = first.payload::<PyStr>() {
            budget.borrow_mut().check_allocation(s.byte_len(), vm)?;
        } else if let Ok(len) = first.length(vm) {
            budget.borrow_mut().check_allocation(len, vm)?;
            budget
                .borrow_mut()
                .charge_steps((len as u64 / 64).max(1), vm)?;
        }
    }
    Ok(())
}

fn collect_metered_iterable(
    iterable: &ArgIterable,
    budget: &Rc<RefCell<PythonBudgetState>>,
    vm: &PythonVm,
) -> PyResult<Vec<PyObjectRef>> {
    let mut items = Vec::new();
    for item in iterable.iter(vm)? {
        budget.borrow_mut().charge_steps(1, vm)?;
        budget
            .borrow_mut()
            .check_allocation(std::mem::size_of::<PyObjectRef>() + 8, vm)?;
        items.push(item?);
    }
    Ok(items)
}

fn format_python_exception(vm: &PythonVm, error: &PyBaseExceptionRef) -> String {
    let mut text = String::new();
    vm.write_exception(&mut text, error)
        .expect("format python exception into string");
    text
}

fn format_python_exception_inner(
    interpreter: &PythonInterpreter,
    error: &PyBaseExceptionRef,
) -> String {
    interpreter.enter(|vm| format_python_exception(vm, error))
}
