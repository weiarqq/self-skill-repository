## Kernel optimization workflow

当任务涉及高性能 kernel 开发、算子优化、跨硬件移植，或要求参考其他项目的优化实现时，
先加载 `kernel-optimize` skill，并按其流程执行。只要求分析时不擅自实现。
必须给出真实参考源码、性能机制与目标适配，不能只读 README/wrapper 后重写 naive kernel。
实现任务的验收包含实际 dispatch、独立 correctness 和同条件性能证据，不以编译通过结束。
阶段通过后自动继续；受权限、硬件或预算阻塞时如实标记，不绕过限制、不虚构测量。
其他任务不需要加载该 skill。本规则不改变用户约束和现有工具权限。
