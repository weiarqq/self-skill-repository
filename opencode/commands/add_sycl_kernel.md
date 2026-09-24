---
description: llama.cpp 算子优化注意事项
agent: build
---

1. 如果是新增算子，则创建新文件来构建算子；
   1.1. 需要在tests文件夹下添加测评文件，测评文件名称统一为 test_${后端名称(CUDA|SYCL|HIP等)}_${算子名称}；
   1.2. 测评对象为新增实现和llama.cpp当前实现的性能对比。
2. 如果是优化已有文件内对应的算子，
   2.1 需要查找对于测评脚本，实现和当前方案的性能对比；
   2.2 如果改动较大，优化方案为创建新的文件并引入，而不是大面积改动原始代码
3. 算子实现可参考当前已有优化方案；
4. oneAPI环境可参考：cmd.exe "/K" '"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" && powershell'  
5. 代码最小改动原则，尽量按照新增文件实现，通过函数引入的方式来接入优化；
6. 你可以激活Visual Studio开发环境
7. Visual Studio开发环境 cmake路径： C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
8. 测试编译时 默认使用 -j16来指定线程数量
9. 禁止主动使用增大内存占用的方案！
