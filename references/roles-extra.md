# 词序实验的追加压力测试

2026-12-24。已看到原留出重组在平衡训练的微型 GRU 上满分，新措辞共 48 次分类只错一次。为了检查模板之外的局限，再写八对命令。保持画面中只有红、蓝两块，需要选择的目标清楚。不会改动或训练已有模型。这些句子故意引入代词、否定、改口等不在训练中的结构，探索性结果不能当成用户真实指令分布的估计。语料里的 {x} 是要求移动的颜色，{y} 是另一颜色。

1. it is the {x} cube that belongs on the target not the {y} cube
2. do not move the {y} cube to the target move the {x} cube instead
3. the {y} cube must stay put the other cube the {x} one goes to the target
4. leave the {y} cube alone and put the other one the {x} cube on the target
5. move the {x} cube not the {y} one to the target
6. move the {y} cube to the target no correction move only the {x} cube there
7. do not keep the {x} cube in place bring it to the target and leave the {y} cube alone
8. for the target select the {x} cube reject the {y} cube

附加指标为 16 句的选色数和 8 对指令都选对的对数。仅在冻结语言模块上评分，物理成绩另见原组。
