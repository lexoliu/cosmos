(module
  (import "cosmos:processor/display@0.1.0" "print" (func $display_print (param i32 i32)))
  (memory (export "memory") 1)
  (data (i32.const 0) "bench")
  (func (export "tick")
    i32.const 0
    i32.const 5
    call $display_print)
)
