/* 全书 13 章中英双语术语词典（悬停或点击高亮术语即可查看释义） */
window.TEXTBOOK_GLOSSARY = {
  "self-attention": {
    "en": "Self-Attention",
    "zh": "自注意力机制",
    "def": "序列中每个元素都去“看”整个序列里的所有元素，根据相关性动态分配权重，再加权汇总信息，从而生成融合全局上下文的新表示。",
    "tip": "核心优势：一次并行看全局，任意两词距离都是 O(1)。"
  },
  "query-key-value": {
    "en": "Query / Key / Value (Q, K, V)",
    "zh": "查询 / 键 / 值",
    "def": "把同一个输入向量分别线性投影成三种角色：Query 代表“我想找什么”，Key 代表“我有什么特征可供匹配”，Value 代表“我实际携带的内容”。",
    "tip": "类比图书馆检索：用 Q 匹配所有书的标签 K，按匹配度把书的内容 V 加权抄下来。"
  },
  "dot-product": {
    "en": "Dot-Product Attention",
    "zh": "点积注意力",
    "def": "直接计算 qᵀk 来衡量两个向量的相关性，并用矩阵乘法批量并行计算，速度极快；标准 Transformer 还会除以 √d_k 防止数值过大导致 Softmax 梯度消失。",
    "tip": "对比 Additive Attention（拼接后过 tanh），点积更适合 GPU 矩阵并行。"
  },
  "additive-attention": {
    "en": "Additive Attention",
    "zh": "加性注意力",
    "def": "先把 q 和 k 拼接或相加，经过 tanh 非线性激活后再乘权重向量得到打分：α = Wᵀ tanh(W_q a_i + W_k a_j)。",
    "tip": "常见于早期 Bahdanau Attention，并行效率不如点积。"
  },
  "softmax": {
    "en": "Softmax",
    "zh": "归一化指数函数",
    "def": "把一组任意实数打分（可正可负）转成总和为 1 的非负概率分布，且放大高分项、压低低分项。",
    "tip": "在 Attention 中用于把原始相关性分数 α 变成权重 α'。"
  },
  "multi-head": {
    "en": "Multi-Head Self-Attention",
    "zh": "多头自注意力",
    "def": "用多组独立的 (W_q, W_k, W_v) 并行做多次自注意力，让不同“头”关注不同类型的相关性（如语法修饰、指代关系、局部搭配），最后拼接并乘 W^O 融合。",
    "tip": "就像读一句话时，一只眼看主谓宾，另一只眼看时间地点。"
  },
  "positional-encoding": {
    "en": "Positional Encoding",
    "zh": "位置编码",
    "def": "因为自注意力把输入当“无序向量集合”（天涯若比邻），必须给每个位置加上独一无二的位置向量 e_i（可手工用正余弦构造，也可从数据学习），模型才知道词序。",
    "tip": "必考点：不加位置编码，打乱词序输出集合不变（排列等变性）。"
  },
  "receptive-field": {
    "en": "Receptive Field",
    "zh": "感受野",
    "def": "输出特征图上某一个点能够“看到”的原始输入区域大小。CNN 的感受野是人工固定大小的局部窗口，而 Self-Attention 的感受野是全局且可学习的。",
    "tip": "课件名言：CNN 是简化版 Self-Attention，Self-Attention 是感受野可学习的 CNN。"
  },
  "inductive-bias": {
    "en": "Inductive Bias",
    "zh": "归纳偏置",
    "def": "模型结构自带的先验假设（如 CNN 假设“局部相邻像素更相关、平移不变”）。归纳偏置强则数据少时不易过拟合；偏置弱则数据海量时上限更高。",
    "tip": "解释了为何数据少时 CNN 赢、数据上亿时 ViT（Self-Attention）反超。"
  },
  "seq2seq": {
    "en": "Sequence-to-Sequence (Seq2Seq)",
    "zh": "序列到序列模型",
    "def": "输入一段长度不定的序列、输出另一段长度也不一定相同的序列（如机器翻译、语音识别、摘要），由 Encoder 和 Decoder 两大部分组成。",
    "tip": "Transformer 最初就是为机器翻译（Seq2Seq）提出的。"
  },
  "residual": {
    "en": "Residual Connection",
    "zh": "残差连接（跳跃连接）",
    "def": "把模块输入直接加到模块输出上：output = x + F(x)。它为反向传播铺设“梯度高速公路”，缓解深层网络梯度消失。",
    "tip": "在 Transformer 图中对应 'Add & Norm' 里的 'Add'。"
  },
  "layer-norm": {
    "en": "Layer Normalization (LN)",
    "zh": "层归一化",
    "def": "对**单个样本（单个 token 向量）**内部的所有特征维度求均值 m 和标准差 σ 再归一化，完全不依赖 Batch 大小，特别适合变长序列和 Transformer。",
    "tip": "对比 Batch Norm（跨样本按通道统计）：CV 常用 BN，NLP/大模型首选 LN。"
  },
  "autoregressive": {
    "en": "Autoregressive (AT)",
    "zh": "自回归生成",
    "def": "解码器像挤牙膏一样一个 token 接一个 token 地生成：每一步把之前已经生成的结果重新喂回输入，用来预测下一个词，直到输出 <END>。",
    "tip": "缺点：推理阶段必须串行，无法像 Encoder 那样一次并行吐出全部输出。"
  },
  "masked-self-attention": {
    "en": "Masked Self-Attention",
    "zh": "掩码自注意力（因果注意力）",
    "def": "在 Decoder 中把未来位置的注意力分数设为 -∞（Softmax 后变 0），确保生成第 t 个词时只能看到位置 1..t，绝对不能“偷看”后面的标准答案。",
    "tip": "保证训练时虽可并行计算，但信息流严格与推理时的逐字生成一致。"
  },
  "cross-attention": {
    "en": "Cross-Attention",
    "zh": "交叉注意力",
    "def": "连接 Encoder 与 Decoder 的桥梁：Query 来自 Decoder 当前解码状态，Key 和 Value 来自 Encoder 的输出表示，让解码器按需“回头查阅”源序列。",
    "tip": "口诀：解码器发问（Q），编码器提供索引和内容（K, V）。"
  },
  "teacher-forcing": {
    "en": "Teacher Forcing",
    "zh": "教师强制",
    "def": "训练 Decoder 时，不喂模型自己上一步猜的词，而是直接把标准答案（Ground Truth）作为下一步输入，从而能大幅加快训练并支持并行计算。",
    "tip": "副作用：导致训练与测试分布不一致，即 Exposure Bias（暴露偏差）。"
  },
  "exposure-bias": {
    "en": "Exposure Bias",
    "zh": "暴露偏差",
    "def": "训练时 Decoder 永远只见过完美的 Ground Truth 输入（温室环境），到了测试时却要面对自己可能出错的预测输出，导致一步错、步步错。",
    "tip": "缓解手段：Scheduled Sampling / Parallel Scheduled Sampling（训练时故意掺一点错词）。"
  },
  "guided-attention": {
    "en": "Guided / Monotonic Attention",
    "zh": "引导注意力 / 单调注意力",
    "def": "在语音合成（TTS）或语音识别等输入输出严格按顺序对齐的任务中，给注意力矩阵加正则约束，要求关注焦点必须从左到右单调推进，避免漏字或鬼畜重复。",
    "tip": "对应课件“发财发财发财”漏词的经典演示。"
  },
  "beam-search": {
    "en": "Beam Search",
    "zh": "束搜索",
    "def": "介于贪心搜索（每步只留 1 条路）和穷举搜索（保留所有 V^T 条路）之间的折中解码策略：每步只保留累计概率最高的 k 条候选路径（Beam Width = k）。",
    "tip": "注意：开放式文本创作中过大的 Beam Search 反而会引发重复退化，需要适当随机采样。"
  },
  "truncated-attention": {
    "en": "Local / Truncated Attention",
    "zh": "局部 / 截断自注意力",
    "def": "只计算每个 token 左右固定小窗口内的注意力，窗外直接置 0，复杂度从 O(N²) 降为 O(N·w)，思路类似 CNN。",
    "tip": "课件在语音（10ms 一帧，序列极长）和高效注意力两部分都重点讲到。"
  },
  "global-attention": {
    "en": "Global Attention",
    "zh": "全局注意力（特殊 Token 枢纽）",
    "def": "在序列里加入少量“领导人”特殊 Token，它们看所有普通 Token，所有普通 Token 也只看它们；普通 Token 之间不再两两互看，大幅降低计算量。",
    "tip": "常与 Local/Stride 组合，形成 Longformer、Big Bird。"
  },
  "linformer": {
    "en": "Linformer / Low-Rank Attention",
    "zh": "低秩注意力（代表性 Key）",
    "def": "利用“注意力矩阵有很多冗余列（低秩）”的发现，把 N 个 Key 和 Value 线性投影压缩成 K ≪ N 个代表性向量，矩阵变 N×K，复杂度降至 O(NK)。",
    "tip": "关键陷阱：不能压缩 Query！因为 Query 个数决定了输出序列长度。"
  },
  "linear-attention": {
    "en": "Linear Attention / Performer",
    "zh": "线性注意力（改矩阵乘法顺序）",
    "def": "利用核函数近似 exp(qᵀk) ≈ φ(q)ᵀφ(k) 拆开 Softmax，从而把三矩阵乘法顺序从 V(KᵀQ) 的 O(N²d) 改为 (VKᵀ)Q 的 O(Nd²)，当 N ≫ d 时呈数量级加速。",
    "tip": "课件最后最精彩的数学推导：矩阵乘法结合律决定复杂度！"
  },
  "activation-function": {
    "en": "Activation Function",
    "zh": "激活函数",
    "def": "加在神经元线性加权和之后的非线性函数（如 Sigmoid、ReLU）。若没有非线性激活函数，多层神经网络叠加起来本质上仍等价于单层线性模型。",
    "tip": "理想阶跃函数不可导，因此实际使用平滑的 Sigmoid 或分段线性的 ReLU。"
  },
  "universal-approximation": {
    "en": "Universal Approximation Theorem",
    "zh": "万有逼近定理",
    "def": "只需一个包含足够多神经元的隐藏层，多层前馈神经网络就能以任意精度逼近任意复杂的连续函数（Hornik et al., 1989）。",
    "tip": "理论说明单隐层足够宽也能拟合，但“深度”让网络用指数级更少的参数分层提取特征。"
  },
  "backpropagation": {
    "en": "Backpropagation (BP)",
    "zh": "反向传播算法",
    "def": "利用微积分链式法则，从输出层损失函数出发逐层向输入层回传误差梯度，从而高效求出损失对网络中每一个权重参数的偏导数。",
    "tip": "核心公式：∂l/∂w = (∂l/∂a)·(∂a/∂z)·(∂z/∂w)，先前向算激活值，再反向乘梯度。"
  },
  "gradient-descent": {
    "en": "Gradient Descent (GD / SGD)",
    "zh": "梯度下降算法",
    "def": "沿损失函数梯度的反方向迭代更新参数：w ← w - η·∇L(w)，其中 η 为学习率，逐步寻找令损失最小的最优参数。",
    "tip": "梯度指向函数上升最快的方向，所以加负号就是下降最快的方向。"
  },
  "vanishing-gradient": {
    "en": "Vanishing Gradient Problem",
    "zh": "梯度消失问题",
    "def": "深层网络反向传播时，链式法则连乘多个小于 1 的导数（如 Sigmoid 导数最大仅 0.25），导致靠近输入层的浅层网络梯度趋近于 0，几乎学不动。",
    "tip": "四大解法：预训练+微调、ReLU 非饱和激活、残差连接、BatchNorm 归一化。"
  },
  "relu": {
    "en": "ReLU / Leaky ReLU",
    "zh": "修正线性单元",
    "def": "ReLU(z) = max(0, z)，在正区间导数恒为 1，彻底打破 Sigmoid 饱和区的梯度消失；Leaky ReLU 在负区间保留微小斜率 αz，防止神经元永久“死亡”。",
    "tip": "计算极快、自带稀疏性，是现代深度网络的默认标配激活函数。"
  },
  "batch-norm": {
    "en": "Batch Normalization (BN)",
    "zh": "批归一化",
    "def": "在每个 mini-batch 内按通道统计均值和方差，将隐藏层输入强制拉回均值 0、方差 1 的标准分布，再通过可学习参数 γ（缩放）与 β（偏移）恢复表达能力。",
    "tip": "测试时单样本无 batch 统计量，需改用训练期累积的全局均值和方差。"
  },
  "internal-covariate-shift": {
    "en": "Internal Covariate Shift",
    "zh": "内部协变量偏移",
    "def": "训练过程中前面层参数的更新导致后面层输入的数值分布不断漂移，甚至滑入激活函数饱和区，拖慢收敛或引发训练崩塌。",
    "tip": "BatchNorm 的直接动机就是缓解这一现象，让每层输入分布尽量稳定。"
  },
  "group-norm": {
    "en": "IN / GN (Instance & Group Norm)",
    "zh": "实例归一化 / 组归一化",
    "def": "不依赖 Batch 大小的归一化方法：IN 对单样本单通道做空间归一化（常用于风格迁移/图像生成）；GN 将通道分成若干组在单样本组内归一化（小 Batch 稳定）。",
    "tip": "记忆口诀：BN 跨样本，LN 全通道，IN 单通道，GN 分组算。"
  },
  "momentum": {
    "en": "Momentum",
    "zh": "动量优化器",
    "def": "模仿物理小球滚下山坡的惯性，用历史梯度的指数加权平均 m_t = β·m_{t-1} + (1-β)·g_t 来更新参数，抑制锯齿震荡并冲过局部小坑与鞍点。",
    "tip": "缺点：所有参数仍共用同一个全局学习率。"
  },
  "adagrad": {
    "en": "Adagrad",
    "zh": "自适应梯度算法",
    "def": "为每个参数单独维护历史梯度平方和的平方根 σ_t 作为分母，梯度大的维度自动减小步长、梯度小的维度放大步长，用一阶导近似二阶曲率效应。",
    "tip": "致命缺陷：分母单调累加只增不减，训练后期学习率趋近于 0（“早衰”）。"
  },
  "rmsprop": {
    "en": "RMSProp",
    "zh": "均方根传递优化器",
    "def": "改进 Adagrad 的“早衰”问题，把历史梯度平方的无限累加改为带衰减系数 α 的指数移动平均 σ_t² = α·σ_{t-1}² + (1-α)·g_t²，只关注近期梯度幅度。",
    "tip": "α 越大代表记忆越长，自适应调节每个参数的步长而不会早衰。"
  },
  "adam": {
    "en": "Adam (Adaptive Moment Estimation)",
    "zh": "自适应矩估计优化器",
    "def": "集大成者：同时结合 Momentum（一阶矩 m_t 控制方向惯性）与 RMSProp（二阶矩 v_t 控制自适应步长），并加入初期偏差修正项，默认超参 α=0.001, β₁=0.9, β₂=0.999。",
    "tip": "深度学习最常用的默认首选优化器。"
  },
  "overfitting": {
    "en": "Overfitting & Underfitting",
    "zh": "过拟合与欠拟合",
    "def": "过拟合指模型把训练集噪声与特例背了下来（训练好、测试差，泛化弱）；欠拟合指模型连训练集的基本规律都没学好（训练和测试都差）。",
    "tip": "课件树叶类比：误以为树叶必须有锯齿=过拟合；误以为绿色的都是树叶=欠拟合。"
  },
  "early-stopping": {
    "en": "Early Stopping",
    "zh": "早停法",
    "def": "训练时同步监控验证集（Validation Set）损失，在验证集损失停止下降并开始反弹上升的拐点立即停止训练，防止继续过拟合训练集。",
    "tip": "注意监控的是验证集而非测试集，否则会造成测试集信息泄露。"
  },
  "regularization": {
    "en": "L1 / L2 Regularization",
    "zh": "L1 / L2 正则化",
    "def": "在损失函数中加上参数范数惩罚项，依据奥卡姆剃刀偏好简单模型。L2（Weight Decay）让权重整体变小但不为 0；L1（Always Delete）迫使大量权重精确归零，自动特征选择。",
    "tip": "对比：L2 解唯一稳定但对异常值敏感；L1 强稀疏抗异常值但解不稳定。"
  },
  "dropout": {
    "en": "Dropout",
    "zh": "随机失活",
    "def": "神经网络专属正则化：每次训练随机以概率 p% 临时屏蔽部分神经元（网络变瘦），强迫网络不依赖单一路径；测试时不丢弃，但所有权重需乘以 (1-p%) 保持输出期望一致。",
    "tip": "本质可看作训练大量共享权重的子网络并做集成平均（Ensemble）。"
  },
  "cnn": {
    "en": "Convolutional Neural Network (CNN)",
    "zh": "卷积神经网络",
    "def": "专为图像等网格结构数据设计的神经网络，通过局部连接、权值共享和池化下采样三大归纳偏置，用极少参数高效提取从边缘纹理到物体语义的分层特征。",
    "tip": "与全连接网络相比，CNN 参数量骤降数个数量级且天然具备平移不变性。"
  },
  "convolution": {
    "en": "2D Convolution / Filter (Kernel)",
    "zh": "二维卷积与卷积核",
    "def": "用一个小型权重矩阵（Filter/Kernel，如 3×3）在输入图像上按步幅滑窗，逐窗口做元素对应相乘再求和（内积），输出代表某种局部模式匹配强度的特征图。",
    "tip": "彩色多通道图像中，单个卷积核的深度必须等于输入通道数，各通道卷积结果相加汇成 1 张输出特征图。"
  },
  "weight-sharing": {
    "en": "Weight Sharing",
    "zh": "权值共享",
    "def": "同一个卷积核（同一套权重参数）在整张图像的各个空间位置重复滑动使用，因为“鸟嘴”出现在左上角和正中间用的是同一个检测器。",
    "tip": "对应图像 Property 2，使网络大幅减参并获得平移等变性。"
  },
  "stride-padding": {
    "en": "Stride & Zero Padding",
    "zh": "步幅与零填充",
    "def": "Stride(S) 控制卷积核每次滑动的格数，步幅越大输出越小；Zero Padding(P) 在图像外圈补 0，用于保持特征图尺寸不变并避免边缘像素信息丢失。",
    "tip": "必背输出尺寸公式：O = floor((W - K + 2P) / S) + 1。"
  },
  "feature-map": {
    "en": "Feature Map",
    "zh": "特征图",
    "def": "单个卷积核滑过整张输入图像后产生的二维响应矩阵。有多少个卷积核，就会生成多少个通道的特征图（Each filter is a channel）。",
    "tip": "可以把多层特征图看成一张“通道数越来越多、宽高越来越小”的新图像。"
  },
  "max-pooling": {
    "en": "Max Pooling",
    "zh": "最大池化",
    "def": "在局部窗口（如 2×2）内只保留最大值作为输出的下采样操作，无任何可学习参数，可压缩特征图尺寸、减少计算量并提供局部平移鲁棒性。",
    "tip": "反例考点：AlphaGo 下围棋不能用 Max Pooling，因为去掉一行一列棋盘规则全变了！"
  },
  "flatten": {
    "en": "Flatten",
    "zh": "展平层",
    "def": "将卷积与池化提取出的三维特征图张量（C×H×W）按顺序拉直成一维长向量，从而接入末端的全连接分类器（FC + Softmax）。",
    "tip": "在经典 CNN（如 VGG16）中，Flatten 后的第一层全连接往往占据全网 80% 以上的参数量。"
  },
  "gradient-ascent": {
    "en": "Gradient Ascent Visualization",
    "zh": "梯度上升特征可视化",
    "def": "固定已训练好的 CNN 参数，转而把输入图像 x 当作变量，用梯度上升寻找令某个卷积核或类别输出最大的图像 x* = argmax_x a^k，用来窥探模型“眼里看到了什么”。",
    "tip": "不加正则直接最大化类别输出 y_i 会得到人眼看不懂的白噪声，说明深度网络易受对抗欺骗。"
  },
  "gan": {
    "en": "Generative Adversarial Network (GAN)",
    "zh": "生成对抗网络",
    "def": "由生成器 G 和判别器 D 组成的双网络博弈框架（Goodfellow et al., 2014）：G 努力把随机噪声变成以假乱真的数据，D 努力分辨真假，两者在零和对抗中共同进化。",
    "tip": "核心价值：D 给了 G 全局结构损失，G 给了 D 源源不断的高质量负样本。"
  },
  "generator": {
    "en": "Generator (G)",
    "zh": "生成器",
    "def": "接收从简单先验分布（如正态分布）采样的低维随机噪声向量 z，通过神经网络映射生成高维样本 x = G(z)（如图像、文本），隐式定义生成分布 P_G。",
    "tip": "训练目标：固定 D，更新 G 让 D(G(z)) 尽可能接近 1（骗过判别器）。"
  },
  "discriminator": {
    "en": "Discriminator (D)",
    "zh": "判别器",
    "def": "接收一个高维样本 x（来自真实数据集或生成器），输出一个标量分数 D(x) 评估其真实度（原版 GAN 经 Sigmoid 输出 0~1 概率，WGAN 中称为 Critic 去掉 Sigmoid）。",
    "tip": "训练目标：固定 G，更新 D 给真样本打高分（≈1）、给假样本打低分（≈0）。"
  },
  "autoencoder": {
    "en": "Auto-Encoder (AE)",
    "zh": "自编码器",
    "def": "由 Encoder（将高维输入压缩为低维瓶颈向量 code）和 Decoder（从 code 重构原输入）组成的无监督网络，衍生出降噪自编码器（DAE）和带跳跃连接的 U-Net。",
    "tip": "直接用像素级重构误差训练生成器的痛点：无法捕捉像素间的高层结构相关性，容易生成模糊图像。"
  },
  "minimax-game": {
    "en": "Minimax Game",
    "zh": "极小极大博弈",
    "def": "GAN 的核心优化形式 G* = argmin_G max_D V(G, D)：内层 D 最大化价值函数以拉大真假差距（等价于估算分布散度），外层 G 最小化该最大值以逼近真实分布。",
    "tip": "当 P_G = P_data 时达到纳什均衡：最优判别器处处输出 D*(x) = 0.5，V(G, D*) = -2 log 2。"
  },
  "js-divergence": {
    "en": "Jensen-Shannon Divergence (JSD)",
    "zh": "JS 散度",
    "def": "基于 KL 散度构造的对称分布距离度量，取值范围 [0, log 2]。原版 GAN 在最优判别器 D* 下等价于最小化 2·JSD(P_data || P_G) - 2 log 2。",
    "tip": "致命伤：当 P_G 与 P_data 无重叠时，JSD 恒等于常数 log 2，梯度完全消失！"
  },
  "nsgan": {
    "en": "Non-Saturating GAN (NSGAN)",
    "zh": "非饱和 GAN 目标函数",
    "def": "实际工程中把生成器的损失从原始 MMGAN 的最小化 log(1 - D(G(z))) 改为最小化 -log D(G(z))（即最大化 log D(G(z))），解决训练初期 D(G(z))≈0 时的梯度消失。",
    "tip": "训练初期假图一眼假、D(x)≈0：此时 log(1-D) 坡度极缓，而 -log(D) 坡度极陡！"
  },
  "mode-collapse": {
    "en": "Mode Collapse",
    "zh": "模式崩塌",
    "def": "GAN 训练中的典型病症：生成器发现某几种特定样本特别容易骗过判别器后，就只反复生成这几种雷同样本，丧失对真实数据分布多样性的覆盖。",
    "tip": "好比考生发现背一篇万能模板就能拿高分，从此不管什么题目都写同一篇。"
  },
  "lsgan": {
    "en": "Least Squares GAN (LSGAN)",
    "zh": "最小二乘 GAN",
    "def": "把判别器末端的 Sigmoid 交叉熵分类换成线性输出与均方误差（MSE）回归（真图标 1、假图标 0），消除 Sigmoid 饱和平坦区，持续把远离决策面的假样本推向真实分布。",
    "tip": "一句大白话：把二分类改成线性回归，治好假样本卡在饱和区“不动了”的毛病。"
  },
  "wasserstein-distance": {
    "en": "Wasserstein Distance / Earth Mover's Distance (EMD)",
    "zh": "Wasserstein 距离（推土机距离）",
    "def": "把一个概率分布看作土堆、另一个看作目标坑位，将土堆搬成目标形状所需的最小平均搬运距离。即使两分布毫无重叠，EMD 依然能平滑反映远近并提供有效梯度。",
    "tip": "WGAN 的数学核心，彻底解决 JS 散度在不重叠区域梯度归零的顽疾。"
  },
  "lipschitz-constraint": {
    "en": "1-Lipschitz Continuity",
    "zh": "1-Lipschitz 连续约束",
    "def": "要求函数不能剧烈跳变：对任意两点满足 |D(x₁) - D(x₂)| ≤ |x₁ - x₂|（等价于可微函数处处梯度范数 ‖∇_x D(x)‖ ≤ 1）。这是 WGAN 用神经网络近似 EMD 的必要前提。",
    "tip": "若不加 Lipschitz 限制，WGAN 的判别器会把真图拉到 +∞、假图拉到 -∞ 导致发散。"
  },
  "wgan-gp": {
    "en": "WGAN with Gradient Penalty (WGAN-GP)",
    "zh": "梯度惩罚 WGAN",
    "def": "用软性的梯度惩罚项替代粗暴的权重裁剪（Weight Clipping）：只在真实样本与生成样本的随机线性插值连线上采样，惩罚 ‖∇_x D(x)‖ 偏离 1 的程度。",
    "tip": "既避免了 Weight Clipping 导致的容量萎缩与梯度爆炸，又大幅提升了收敛稳定性。"
  },
  "spectral-norm": {
    "en": "Spectral Normalization",
    "zh": "谱归一化",
    "def": "通过对判别器每一层权重矩阵除以其最大奇异值（谱范数），从网络参数结构上严格保证整个判别器处处满足 1-Lipschitz 约束（Miyato et al., ICLR 2018）。",
    "tip": "计算轻量且无需额外采样插值点，广泛用于现代大型 GAN（如 BigGAN、StyleGAN 变体）。"
  },
  "conditional-gan": {
    "en": "Conditional GAN (cGAN)",
    "zh": "条件生成对抗网络",
    "def": "在生成器 G(c, z) 和判别器 D(c, x) 中同时注入控制条件 c（如类别标签、文本描述、语义分割图），实现可控生成（Text-to-Image、Image-to-Image）。",
    "tip": "必考陷阱：判别器 D 必须同时输入 c 和 x 并加入“真图但错条件”负样本，否则 G 会直接忽略条件 c！"
  },
  "patchgan": {
    "en": "PatchGAN",
    "zh": "局部块判别器",
    "def": "Pix2Pix 提出的判别器设计：不再对整张大图只输出一个真假标量，而是用全卷积网络对图像上每个局部 N×N Patch 独立打真假分再求平均，专注捕捉高频清晰纹理。",
    "tip": "参数量少、可适配任意分辨率图像，配合 L1 重构损失可同时兼顾全局结构与局部锐利。"
  },
  "vae-gan": {
    "en": "VAE-GAN",
    "zh": "变分自编码-生成对抗混合模型",
    "def": "将 VAE（Encoder+Decoder）与 GAN（Discriminator）串联：用判别器中间层的特征相似度替代脆弱的像素级 MSE 作为重构损失，兼得稳定编码与清晰生成。",
    "tip": "判别器需要同时区分三类图：真实图（real）、随机生成图（gen）与重构图（recon）。"
  },
  "one-hot": {
    "en": "One-hot Encoding (1-of-N)",
    "zh": "独热编码",
    "def": "为词表中每个词分配一个与词表等长的向量，仅该词对应位置为 1、其余全为 0。维度极高且任意两词正交，无法反映语义相似度。",
    "tip": "遇到词表外新词（OOV）只能统一塞进 Other 维，或改用 Word Hashing。"
  },
  "word-embedding": {
    "en": "Word Embedding",
    "zh": "词嵌入（词向量）",
    "def": "将离散单词映射到低维连续稠密向量空间，语义相近的词（如 cat 与 dog）在向量空间中的距离也相近。",
    "tip": "静态词嵌入（如 Word2Vec）每个词只有一个固定向量，无法区分一词多义。"
  },
  "word-hashing": {
    "en": "Word Hashing (Letter N-gram)",
    "zh": "词哈希编码",
    "def": "把单词拆成连续字母片段（如 3-gram：a-p-p, p-p-l, p-l-e）并在 26×26×26 维向量中对应位置置 1，既控制维度又能处理未登录新词。",
    "tip": "对应 Chap 4 课件 P9，用于突破传统 1-of-N 编码对生僻词无能为力的困境。"
  },
  "slot-filling": {
    "en": "Slot Filling",
    "zh": "槽位填充",
    "def": "对话系统中的经典序列标注任务：判断句子中每个词属于哪个语义槽位（如出发地、目的地、时间或 Other）。",
    "tip": "同一个词 Guangzhou 到底是出发地还是目的地，必须结合上下文动词 arrive/leave 才能判断。"
  },
  "rnn": {
    "en": "Recurrent Neural Network (RNN)",
    "zh": "循环神经网络",
    "def": "专为变长序列设计的神经网络：将上一时间步的隐藏状态（Memory）保存下来，与当前时间步的输入共同送入同一套权重计算，按时间逐步展开。",
    "tip": "核心特征：跨时间步参数共享（同一网络反复使用）+ 对输入顺序敏感。"
  },
  "hidden-state": {
    "en": "Hidden State (Memory)",
    "zh": "隐藏状态（记忆向量）",
    "def": "RNN 在每个时间步输出的内部状态向量 aᵗ（或 hᵗ），用来压缩并携带截至当前为止的全部历史上下文信息，传递给下一时间步。",
    "tip": "在普通 RNN 中，每一步都会用新状态覆盖旧记忆，导致远期信息容易衰减丢失。"
  },
  "bidirectional-rnn": {
    "en": "Bidirectional RNN (Bi-RNN)",
    "zh": "双向循环神经网络",
    "def": "同时运行一个从左到右（正向）和一个从右到左（反向）的 RNN，并在每个时间步将两者的隐藏状态拼接，使输出同时看到上文与下文。",
    "tip": "适合整句已知的序列标注与理解任务，但不适合实时逐字生成的自回归解码。"
  },
  "elman-jordan": {
    "en": "Elman & Jordan Network",
    "zh": "Elman 与 Jordan 循环网络",
    "def": "两种早期经典 RNN 变体：Elman 网络把上一时刻的隐藏层输出存进记忆传给下一步；Jordan 网络把上一时刻的最终网络输出 yᵗ 存进记忆传给下一步。",
    "tip": "Jordan 网络的记忆有明确目标监督，但隐藏层表征容量通常不如 Elman（现代 RNN 默认采用 Elman 形式）。"
  },
  "bptt": {
    "en": "Backpropagation Through Time (BPTT)",
    "zh": "随时间反向传播",
    "def": "把 RNN 按时间步展开成很深的前馈网络后，沿时间轴从后往前应用链式法则计算共享权重梯度的训练算法。",
    "tip": "因为每个时间步反复乘以同一个循环权重 W，长序列上极易产生梯度消失或梯度爆炸。"
  },
  "gradient-vanishing-exploding": {
    "en": "Gradient Vanishing & Exploding",
    "zh": "梯度消失与梯度爆炸",
    "def": "长序列 RNN 在反向传播时因反复连乘同一权重 w（类似 w⁹⁹⁹），若 |w|>1 梯度呈指数爆炸（悬崖），若 |w|<1 梯度呈指数趋近 0（平原），导致误差曲面极度崎岖。",
    "tip": "梯度爆炸可用 Gradient Clipping 治标，梯度消失核心靠 LSTM/GRU 的加法记忆通道解决。"
  },
  "gradient-clipping": {
    "en": "Gradient Clipping",
    "zh": "梯度裁剪",
    "def": "当反向传播算出的梯度范数超过预设阈值时，按比例将其强行截断回阈值内，防止参数更新一步“飞出悬崖”。",
    "tip": "由 Razvan Pascanu (ICML 2013) 经典图示提出，是训练 RNN/LSTM/Transformer 的标配稳压技巧。"
  },
  "lstm": {
    "en": "Long Short-Term Memory (LSTM)",
    "zh": "长短期记忆网络",
    "def": "用带有细胞状态 cᵗ 和三个门控（输入门、遗忘门、输出门）的特殊神经元替代普通 RNN 单元，每个单元有 4 个输入（主输入 + 3 个门控信号）、参数量约为普通 RNN 的 4 倍。",
    "tip": "必背：LSTM 主要解决梯度消失（不能自动消除梯度爆炸），因为细胞状态采用“加法”更新！"
  },
  "cell-state": {
    "en": "Memory Cell / Cell State (cᵗ)",
    "zh": "记忆细胞状态",
    "def": "LSTM 内部专门用于长期记忆的“信息高速公路”，通过加法公式 c' = g(z)f(z_i) + c·f(z_f) 更新，只要遗忘门打开，历史信息就能几乎无损地长距离直通。",
    "tip": "区分 cᵗ（长期慢变记忆）与 hᵗ（短期隐藏输出）。"
  },
  "forget-input-output-gate": {
    "en": "Forget / Input / Output Gate",
    "zh": "遗忘门 / 输入门 / 输出门",
    "def": "由 Sigmoid 激活函数（输出 0~1）控制的三个阀门：输入门决定新信息能否写入记忆，遗忘门决定旧记忆保留还是清空，输出门决定当前记忆是否对外暴露。",
    "tip": "Sigmoid≈1 代表“开门放行”，Sigmoid≈0 代表“关门阻断”。"
  },
  "gru": {
    "en": "Gated Recurrent Unit (GRU)",
    "zh": "门控循环单元",
    "def": "Cho et al. (EMNLP 2014) 提出的 LSTM 简化版，合并了细胞状态与隐藏状态，且只保留 2 个门（更新门与重置门），参数更少、训练更快、效果常与 LSTM 接近。",
    "tip": "一句话记忆：把输入门和遗忘门联动（忘掉多少就补进多少），比 LSTM 更轻量。"
  },
  "ctc": {
    "en": "Connectionist Temporal Classification (CTC)",
    "zh": "联结主义时间分类",
    "def": "解决“输入序列远长于输出序列且无帧级对齐标注”（如语音识别）的经典方法：在输出词表中加入特殊空符号 φ（null），解码时先合并相邻重复字符再删除 φ。",
    "tip": "加入 φ 后就能清晰区分“好棒”(好φ棒) 与“好棒棒”(好φ棒φ棒)，且训练时穷举所有合法对齐路径。"
  },
  "llm": {
    "en": "Large Language Model (LLM)",
    "zh": "大语言模型",
    "def": "在超大规模无标注文本上通过自监督预训练得到的通用语言模型，像 CV 中的 ImageNet 预训练 CNN 一样，一个底座模型即可赋能众多下游 NLP 任务。",
    "tip": "演进主线：ELMo (94M) → BERT (340M) → GPT-2 (1.5B) → GPT-3 (175B) → GPT-4 (~1.8T)。"
  },
  "contextualized-embedding": {
    "en": "Contextualized Word Embedding",
    "zh": "上下文相关词嵌入",
    "def": "同一个词在不同句子语境下（如 money in the bank、river bank、blood bank）会动态生成不同的词向量表示，彻底攻克静态词向量无法处理一词多义的顽疾。",
    "tip": "ELMo、BERT、GPT 的共同核心贡献，都是为了产出高质量的上下文词表示。"
  },
  "self-supervised-learning": {
    "en": "Self-Supervised Learning",
    "zh": "自监督学习",
    "def": "不需要人工打标签，直接把原始无标注数据 x 拆成输入 x' 和预测目标 x''（如完形填空或预测下一个词），让模型自己给自己出题做监督训练。",
    "tip": "这正是大语言模型能够吞下整个互联网海量文本进行预训练的根本原因。"
  },
  "elmo": {
    "en": "ELMo (Embeddings from Language Models)",
    "zh": "基于语言模型的词嵌入",
    "def": "基于多层双向 RNN/LSTM 语言模型的上下文词向量：分别从左到右和从右到左预测下一个词并拼接隐藏状态，且针对不同下游任务自动学习各层隐藏态的加权系数 α₁, α₂（“我全都要”）。",
    "tip": "缺陷：本质是两个独立单向 RNN 的浅层拼接，双向融合深度不如 BERT。"
  },
  "bert": {
    "en": "BERT (Bidirectional Encoder Representations from Transformers)",
    "zh": "基于 Transformer 编码器的双向表征模型",
    "def": "直接采用 Transformer Encoder 架构，通过 Masked LM（完形填空）和 Next Sentence Prediction（下一句预测）两个自监督任务联合预训练，实现真正的深度双向语义理解。",
    "tip": "开源、擅长 NLU 理解类任务（分类、标注、NLI、抽取式问答），但天生不擅长自由长文本生成。"
  },
  "mlm": {
    "en": "Masked Language Model (MLM)",
    "zh": "掩码语言模型（完形填空）",
    "def": "BERT 的核心预训练任务：随机选中句中 15% 的词（其中 80% 替换为 [MASK]、10% 换随机词、10% 保持原词），利用左右双向完整上下文预测被遮盖的原词。",
    "tip": "10% 随机词 + 10% 保持原词是为了缓解预训练有 [MASK] 而微调无 [MASK] 的分布差异。"
  },
  "nsp": {
    "en": "Next Sentence Prediction (NSP)",
    "zh": "下一句预测",
    "def": "BERT 的第二个预训练任务：输入 [CLS] 句子A [SEP] 句子B，用 [CLS] 位置的输出做二分类，判断 B 是否是 A 在原文中的真实下一句（50% 真实连续，50% 随机拼接）。",
    "tip": "旨在学习句子级（sequence-level）关系，服务于问答与自然语言推理等双句任务。"
  },
  "cls-sep": {
    "en": "[CLS] & [SEP] Special Tokens",
    "zh": "分类标记与分隔标记",
    "def": "BERT 输入端的两个核心特殊标记：[CLS] 放在序列最开头，其最终输出向量汇聚整句语义用于分类任务；[SEP] 用来标示两个句子的边界。",
    "tip": "微调 BERT 时遵循“最小架构改变原则”，只换顶部任务输出头，输入统一用 [CLS]/[SEP] 组织。"
  },
  "extractive-qa": {
    "en": "Extractive Question Answering (e.g., SQuAD)",
    "zh": "抽取式问答",
    "def": "给定文档 D 和问题 Q，答案保证是文档中的连续片段 d_s...d_e。BERT 仅从零学习两个向量（起点向量与终点向量），分别与文档每个词的输出做点积+Softmax 预测起点 s 和终点 e。",
    "tip": "对应 Chap 6 课件 Case 4（P26–P28），是 BERT 微调最巧妙的架构设计之一。"
  },
  "ernie": {
    "en": "ERNIE (Enhanced Representation through Knowledge Integration)",
    "zh": "百度知识增强语义表示模型",
    "def": "针对中文特点改进 BERT 的遮盖策略：不再只遮单个汉字（容易靠固定搭配死背），而是整词/短语/实体级连续遮盖（如同时遮住“哈尔滨”“冰雪”），迫使模型真正学习词义与世界知识。",
    "tip": "对应 Chap 6 课件 P29，解决中文单字 MLM 过于简单的问题。"
  },
  "multilingual-bert": {
    "en": "Multilingual BERT (mBERT)",
    "zh": "多语言 BERT",
    "def": "在 104 种语言的无标注语料上联合训练的单一 BERT 模型，具备惊人的跨语言零样本迁移能力（用英文微调分类器后可直接测中文），并被发现语义空间中存在可分离的“语言偏移向量”。",
    "tip": "训练语料规模对跨语言对齐（MRR）至关重要，且加减中英文平均向量差可实现无监督词级翻译。"
  },
  "gpt": {
    "en": "GPT (Generative Pre-Training)",
    "zh": "生成式预训练模型",
    "def": "采用 Transformer Decoder（仅解码器 + Masked Self-Attention），通过单向从左到右预测下一个词（Next-Token Prediction）进行自监督预训练，天然具备强大文本生成与通用推理能力。",
    "tip": "从 GPT-1 (1.17亿) 到 GPT-2 (15亿) 到 GPT-3 (1750亿) 到 GPT-4 (多模态)，验证了“大力出奇迹”的缩放定律。"
  },
  "zero-few-shot": {
    "en": "Zero-shot & Few-shot Learning",
    "zh": "零样本与少样本学习",
    "def": "不更新模型任何权重参数，仅在提示词（Prompt）中直接下达任务指令（Zero-shot，0 示例）或附带少量输入-输出范例（Few-shot），让大模型举一反三完成新任务。",
    "tip": "高频易错点：Few-shot ≠ Fine-tuning！前者只靠前向推理不改参数，后者靠反向传播更新参数。"
  },
  "emergent-abilities": {
    "en": "Emergent Abilities",
    "zh": "涌现能力",
    "def": "当大语言模型的参数规模、数据量与算力跨越某个临界阈值（如 GPT-3 175B）后，突然展现出小模型完全不具备的上下文学习、逻辑推理与指令遵循能力。",
    "tip": "即课件所说“大力出奇迹”引发的量变到质变。"
  },
  "fine-tuning": {
    "en": "Fine-Tuning",
    "zh": "有监督微调",
    "def": "在预训练好的通用底座模型上，利用特定下游任务的有标注数据进行有监督训练以更新权重，将模型打造成擅长单一任务的“专才”。",
    "tip": "全量微调（Full FT）效果强但显存和存储开销巨大（100 个任务要存 100 份完整模型）。"
  },
  "peft": {
    "en": "Parameter-Efficient Fine-Tuning (PEFT)",
    "zh": "参数高效微调",
    "def": "冻结预训练大模型绝大多数原始权重，仅训练极少量新增参数或原始参数的极小稀疏子集（约 0.01%~5%），实现接近全量微调的性能并大幅节省显存与存储。",
    "tip": "三大主流流派：加法式（Adapter/Prefix/Prompt/P-Tuning）、选择式（BitFit/DiffPruning）、重参数化（LoRA）。"
  },
  "adapter-tuning": {
    "en": "Adapter Tuning",
    "zh": "适配器微调",
    "def": "在 Transformer 各层之间串行插入小型瓶颈神经网络（先降维→非线性→再升维+残差连接），冻结原模型只训练 Adapter（约 3.6% 参数）。",
    "tip": "缺点：改变了模型深度，会在推理阶段引入额外的串行延迟（Latency）。"
  },
  "prefix-tuning": {
    "en": "Prefix Tuning",
    "zh": "前缀微调",
    "def": "在 Transformer 每一层的输入前都拼接一段可学习的连续虚拟前缀向量（约 0.1% 参数）；训练时常外接 MLP 稳定优化，推理时丢弃 MLP 仅保留前缀参数。",
    "tip": "表达能力强，擅长复杂生成任务；缺点是占用序列长度窗口。"
  },
  "prompt-tuning": {
    "en": "Prompt Tuning",
    "zh": "软提示微调",
    "def": "Prefix Tuning 的极简版：仅在最底层的词嵌入输入前拼接一次全局共享的可训练软提示向量（约 0.01% 参数），后续各层不做任何插入。",
    "tip": "参数极省且训练稳定，但表达能力较弱，更适合简单分类任务及大模型场景。"
  },
  "p-tuning": {
    "en": "P-Tuning / P-Tuning v2",
    "zh": "提示编码器微调",
    "def": "针对软提示直接随机初始化易陷局部最优（Discreteness）且各提示词独立无关联（Association）两大缺陷，引入 BiLSTM+MLP 作为 Prompt Encoder 生成连续提示；v2 进一步扩展到每一层。",
    "tip": "对应 Chap 7 课件 P22 & P29。"
  },
  "bitfit": {
    "en": "BitFit (Bias-term Fine-Tuning)",
    "zh": "偏置项微调",
    "def": "典型的选择式 PEFT（Selective PEFT）：冻结全部权重矩阵，仅微调神经网络中所有的偏置参数 bias（仅占 0.04%~0.1%）。",
    "tip": "适合中低数据量的简单分类任务，大数据量复杂任务上限偏低。"
  },
  "diff-pruning": {
    "en": "DiffPruning",
    "zh": "差分剪枝微调",
    "def": "选择式 PEFT 方法：为权重更新量 ΔW 学习一个稀疏的 0/1 二值掩码 mask(z)，使得实际更新 δ = ΔW ⊙ mask(z) 仅落在极少数关键权重上。",
    "tip": "对应 Chap 7 课件 P30。"
  },
  "lora": {
    "en": "LoRA (Low-Rank Adaptation)",
    "zh": "低秩自适应微调",
    "def": "重参数化 PEFT 的绝对王者：冻结原权重 W₀，在旁路增加两个极窄的低秩矩阵 A(r×d_in) 与 B(d_out×r)，使 ΔW = αBA（r ≪ min(d_in, d_out)）；推理时直接合并为 W = W₀ + αBA，零额外推理延迟！",
    "tip": "必考细节：A 高斯随机初始化、B 全零初始化（保证训练起点 ΔW=0），主要加在 Wq/Wk/Wv 等投影矩阵上。"
  },
  "qlora": {
    "en": "QLoRA (Quantized LoRA)",
    "zh": "量化低秩微调",
    "def": "将冻结的预训练大模型主权重先量化压缩至 4-bit，再在其旁路挂载高精度 LoRA 低秩矩阵进行微调，使消费级单卡也能微调超大模型。",
    "tip": "对应 Chap 7 课件 P22 PEFT 总览图中的方法 ②。"
  },
  "intrinsic-dimension": {
    "en": "Low Intrinsic Dimension",
    "zh": "低内在本质维度",
    "def": "LoRA 的核心理论灵感：尽管预训练大模型参数极其庞大（过参数化），但适配某个具体下游任务时真正起决定作用的更新量其实落在一个极低维的子空间里。",
    "tip": "解释了为何秩 r=4 或 r=8 的 LoRA 就能逼近全量微调的效果。"
  },
  "prompt-engineering": {
    "en": "Prompt Engineering",
    "zh": "提示工程",
    "def": "不修改模型任何参数，通过精心设计输入指令、上下文信息、少样本范例与思维引导策略来“改变自己（输入方式）”，充分激发通才大模型的潜能。",
    "tip": "五大核心招式：神奇咒语、提供额外信息/范例、拆分任务、使用工具、多模型讨论协作。"
  },
  "cot": {
    "en": "Chain of Thought (CoT)",
    "zh": "思维链",
    "def": "通过在提示中加入“Let's think step by step”或示范分步推理过程，迫使自回归大模型把复杂问题拆成一步步中间算式再输出答案，本质是用更多输出 token 换取更深的推理计算步数。",
    "tip": "对应 Chap 7 课件 P36 & P55：Zero-shot CoT 曾让 InstructGPT 数学题准确率从 17.7% 飙升至 78.7%。"
  },
  "icl": {
    "en": "In-Context Learning (ICL)",
    "zh": "上下文学习（语境学习）",
    "def": "在提示词里直接给出几组“输入→标签”示范范例，模型不更新任何权重参数即可模仿规律完成新样本预测。最新研究表明超大模型（如 PaLM-540B）在面对翻转错误标签时确实能部分“读懂”范例。",
    "tip": "对应 Chap 7 课件 P46–P48，注意 2022 年与 2023 年两篇论文的认知演进！"
  },
  "self-consistency": {
    "en": "Self-Consistency",
    "zh": "自洽性（多次采样多数投票）",
    "def": "利用语言模型解码时随机采样（投骰子）的特性，对同一难题独立生成多条不同的推理链，最后对得出的答案做多数投票，以显著提升推理确定性与准确率。",
    "tip": "对应 Chap 7 课件 P51：三次得出 3、5、3，少数服从多数选 3。"
  },
  "tot": {
    "en": "Tree of Thoughts (ToT)",
    "zh": "思维树",
    "def": "把“拆分任务 + 随机采样多路径 + 模型自我检查评估”打成组合拳：每一步生成多个候选分支，用模型自己当裁判打分剪枝，沿有希望的分支继续搜索或回溯。",
    "tip": "把线性的思维链（CoT）升级成了树状启发式搜索。"
  },
  "got": {
    "en": "Graph of Thoughts (GoT)",
    "zh": "思维图",
    "def": "比 ToT 更通用的任意图结构思维框架，支持三大超越树结构的操作：① 聚合（Aggregating，合并多条思路）、② 循环细化（Looping/Refining，原地反复打磨）、③ 回溯（Backtracking）。",
    "tip": "对应 Chap 7 课件 P59，期末常考 CoT / ToT / GoT 的递进区别。"
  },
  "rag": {
    "en": "Retrieval-Augmented Generation (RAG)",
    "zh": "检索增强生成",
    "def": "让语言模型外接搜索引擎或自建私有专业知识库：收到问题后先检索相关最新/专业文档片段，再把检索到的额外资料连同原问题一起喂给大模型生成回答，显著缓解幻觉与知识过时。",
    "tip": "对应 Chap 7 课件 P62，属于“使用工具”策略的核心工业落地范式。"
  },
  "multi-agent": {
    "en": "Multi-Agent Collaboration & Debate",
    "zh": "多模型协作与辩论",
    "def": "调度多个大模型各司其职（如 FrugalGPT 路由降本、角色扮演组建 AI 团队、Exchange-of-Thought 多模型讨论辩论并引入裁判模型决定何时停止），克服单一模型的视野盲区。",
    "tip": "注意风险（P73）：若设计不当，模型可能陷入“为反对而反对”的无限拉扯。"
  },
  "non-euclidean": {
    "en": "Non-Euclidean Data",
    "zh": "非欧几里得数据",
    "def": "不像图像像素网格或一维文本那样排列规整的数据结构（如社交网络、分子图、交通网）：每个节点的邻居数量不固定、没有天然的上下左右顺序，强行压平会破坏拓扑结构。",
    "tip": "CNN 依赖固定 3×3 网格，对非欧图数据是“削足适履”，因此诞生了 GNN。"
  },
  "message-passing": {
    "en": "Message Passing",
    "zh": "消息传递机制",
    "def": "图神经网络的核心范式（近朱者赤，近墨者黑）：每一层中，每个节点收集周围邻居发来的特征信息（Aggregation），再与自身旧特征结合并经神经网络变换更新状态（Update/Combination）。",
    "tip": "叠 K 层消息传递，每个节点就能看到 K 跳（K-hop）邻居的信息。"
  },
  "adjacency-matrix": {
    "en": "Adjacency Matrix (A)",
    "zh": "邻接矩阵",
    "def": "用 n×n 矩阵 A 表示 n 个顶点之间的连边关系：A_ij = 1（或边权 w_ij）表示节点 i 与 j 相连，否则为 0。无向图的邻接矩阵天然对称（A = Aᵀ）。",
    "tip": "加上单位矩阵 Â = A + I 表示给每个节点加上自环（聚合时别忘了自己）。"
  },
  "degree-matrix": {
    "en": "Degree Matrix (D)",
    "zh": "度矩阵",
    "def": "一个 n×n 对角矩阵，对角线元素 D_ii 等于节点 i 的度（相连边的条数或边权之和），非对角线元素全为 0。",
    "tip": "在 GCN 中用 D̃^(-1/2) 对特征做归一化，解决度大（交际花）与度小（宅）节点数值失衡问题。"
  },
  "graph-laplacian": {
    "en": "Graph Laplacian (L = D - A)",
    "zh": "图拉普拉斯矩阵",
    "def": "由度矩阵减去邻接矩阵得到的半正定对称矩阵 L = D - A。常用归一化形式包括随机游走归一化 L_rw = D⁻¹L 与对称归一化 L_sym = D^(-1/2) L D^(-1/2)。",
    "tip": "Lf 衡量每个节点与邻居的局部差值，是谱域图傅里叶变换的基石。"
  },
  "dirichlet-energy": {
    "en": "Laplacian Smoothness (fᵀLf)",
    "zh": "图信号全局平滑度（狄利克雷能量）",
    "def": "二次型标量 fᵀLf = ½ Σ_i Σ_j w_ij (f(v_i) - f(v_j))²，等于所有相邻节点信号差值的加权平方和。值越小说明整张图越平滑，值越大说明相邻节点差异越剧烈（高频振荡）。",
    "tip": "特征值 λ 越小对应低频平滑分量，λ 越大对应高频振荡分量。"
  },
  "spectral-gnn": {
    "en": "Spectral-based GNN",
    "zh": "谱域图神经网络",
    "def": "借助图信号处理理论，先用拉普拉斯特征向量矩阵 Uᵀ 把图信号变换到频域做滤波，再用 U 逆变换回顶点域。代表演进：Spectral CNN → ChebNet → GCN。",
    "tip": "依赖固定图的拉普拉斯谱，天然偏向 Transductive（直推式）整图计算。"
  },
  "spatial-gnn": {
    "en": "Spatial-based GNN",
    "zh": "空间域图神经网络",
    "def": "直接在图的拓扑空间上定义邻居聚合规则（如求平均、加权注意力、求和），逐节点传递消息。代表模型：NN4G、GAT、GIN。",
    "tip": "直观灵活，支持 Inductive（归纳式）任务，图结构变化或新增节点也能泛化。"
  },
  "gat": {
    "en": "Graph Attention Networks (GAT)",
    "zh": "图注意力网络",
    "def": "把 Attention 引入空间域 GNN：对节点 i 及其每个邻居 j 动态计算注意力打分 e_ij = a(Wh_i, Wh_j)，经 Softmax 归一化为权重 α_ij 后加权聚合邻居特征，不再对所有邻居一视同仁。",
    "tip": "权重动态依赖节点特征，无需预先知道整张图的结构。"
  },
  "gin": {
    "en": "Graph Isomorphism Network (GIN)",
    "zh": "图同构网络",
    "def": "理论证明表达能力上界可达 Weisfeiler-Lehman (WL) 图同构测试的经典 GNN：采用 Sum（求和）聚合而非 Mean/Max，并配合多层感知机 MLP 更新节点特征。",
    "tip": "必考点：Mean 只保留分布比例，Max 只保留去重集合，唯有 Sum 能完整保留多重集（Multiset）结构！"
  },
  "wl-test": {
    "en": "Weisfeiler-Lehman (WL) Test",
    "zh": "WL 图同构测试",
    "def": "经典图论算法，通过迭代把节点自身标签与邻居标签多重集（Multiset）做单射哈希重标号，来判断两张图结构是否同构。它是普通消息传递 GNN 表达能力的理论天花板。",
    "tip": "GIN 通过“Sum + MLP”逼近单射函数，从而追平 1-WL 测试的区分力。"
  },
  "over-smoothing": {
    "en": "Over-smoothing",
    "zh": "过平滑问题",
    "def": "图神经网络的经典通病：当 GNN 堆叠过多层时，每个节点反复聚合邻居特征，导致整张图上所有节点的表征向量趋于一致、丧失区分度，分类性能大幅退化。",
    "tip": "因此实际工程中 GCN/GAT 通常只堆 2～3 层，很少像 ResNet 那样堆上百层。"
  },
  "chebnet": {
    "en": "ChebNet (Chebyshev Spectral CNN)",
    "zh": "切比雪夫图卷积网络",
    "def": "第二代谱域图卷积：把谱域滤波器参数化为特征值的 K 阶切比雪夫多项式，利用递推关系 T_k(x) = 2xT_{k-1}(x) - T_{k-2}(x) 彻底绕开 O(n³) 特征分解，并天然具备 K 跳空间局部性。",
    "tip": "将 ChebNet 截断到一阶（K=1）并加上重归一化技巧，即得到大名鼎鼎的 GCN。"
  },
  "gcn": {
    "en": "Graph Convolutional Network (GCN)",
    "zh": "图卷积网络（第三代图滤波）",
    "def": "取一阶 ChebNet（K=1, λ_max≈2）并引入重归一化技巧得到的经典公式：H^(l+1) = σ(D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l))，同时连接了谱域滤波与空间域对称归一化聚合。",
    "tip": "记住 Ã = A + I（加自环防忘自己），D̃^(-1/2) 同时兼顾发送者与接收者的度数！"
  },
  "inductive-transductive": {
    "en": "Inductive vs. Transductive Learning",
    "zh": "归纳式学习 vs. 直推式学习",
    "def": "Transductive（直推式）假设训练与测试都在同一张固定图上进行，不能轻易换图（如早期谱域 GNN）；Inductive（归纳式）学的是通用的局部聚合函数，能直接泛化到未见过的新节点或全新图（如空间域 GAT/GIN）。",
    "tip": "对应课件 P39 Spatial vs. Spectral 必考对比表！"
  },
  "graph-pooling": {
    "en": "Graph Pooling",
    "zh": "图池化",
    "def": "类似 CNN 的下采样，把一张大图浓缩成小图或单个全图向量，用于图级分类与降低开销。常见方法包括 Global Pooling、节点丢弃池化（TopKPooling）与节点聚集池化（DiffPool）。",
    "tip": "难点在于图没有规则网格，无法直接划 2×2 滑动窗口。"
  },
  "diffpool": {
    "en": "DiffPool (Differentiable Pooling)",
    "zh": "可微分软聚类图池化",
    "def": "每层 GNN 学习一个软分配矩阵 S ∈ R^(n×k)，把 n 个旧节点软聚类映射为 k 个超节点（Super-node）：X^(l+1) = SᵀZ，A^(l+1) = SᵀAS，实现端到端层次化图浓缩。",
    "tip": "对比 TopKPooling（直接丢弃低分节点，可能损失信息），DiffPool 保留了所有节点信息。"
  },
  "gae": {
    "en": "Graph Auto-Encoder (GAE)",
    "zh": "图自编码器",
    "def": "无监督图表示学习框架：Encoder 用 GCN 将图编码为节点嵌入矩阵 Z = GCN(A, X)；Decoder 用极简内积重构邻接矩阵 A' = σ(ZZᵀ)，通过二元交叉熵（BCE）监督训练。",
    "tip": "必考简答：为什么 Decoder 只用内积？① 逼迫 Z 学好信息；② ZZᵀ 天然对称；③ 无参数训练稳定。"
  },
  "temporal-gnn": {
    "en": "Temporal GNN",
    "zh": "时序图神经网络（动态图）",
    "def": "面向随时间动态演化的图（如交通流、动态社交网），借鉴 RNN 序列建模思想按时间步依次推进图卷积，将上一时刻嵌入传入下一时刻。",
    "tip": "关键约束：只有前后时刻都存在的“重叠节点”才继承上一时刻嵌入，非重叠节点不参与融合。"
  },
  "local-global-explanation": {
    "en": "Local vs. Global Explanation",
    "zh": "局部解释 vs. 全局解释",
    "def": "Local Explanation 回答“为什么模型把这一张具体图片判成猫？”（针对单样本决策，如 Saliency Map、LIME）；Global Explanation 回答“模型脑海里‘猫’到底长什么样？”（针对整个模型，如 Activation Maximization）。",
    "tip": "考前先分清这两大阵营，可解释性整节的脉络就一目了然！"
  },
  "saliency-map": {
    "en": "Saliency Map",
    "zh": "显著图（梯度归因图）",
    "def": "计算预测类别概率 y_k 对每个输入像素 x_n 的偏导数绝对值 |∂y_k / ∂x_n|：偏导数越大，说明微调该像素对预测结果影响越剧烈，即模型越“盯着”这个区域做决策。",
    "tip": "经典排雷案例（课件 P12–P15）：用 Saliency Map 揭穿了 98.4% 高准确率宝可梦分类器其实是在靠 PNG 黑背景作弊！"
  },
  "lime": {
    "en": "LIME (Local Interpretable Model-Agnostic Explanations)",
    "zh": "局部可解释、模型无关解释方法",
    "def": "用一个简单可解释的代理模型（如线性模型）在待解释样本的“局部邻域”内拟合复杂黑盒模型的行为。步骤：① 选定样本 → ② 附近随机采样（如随机删超像素） → ③ 拟合线性模型 → ④ 用线性权重 w_m 解释各部件贡献。",
    "tip": "为什么只能拟合局部？因为简单线性模型全局上模仿不了深度神经网络，但在小邻域内可以近似切平面！"
  },
  "superpixel": {
    "en": "Superpixel",
    "zh": "超像素（图像语义块）",
    "def": "把图像中颜色、纹理相近且空间相邻的像素聚合成一个个小区域块（Segments）。在图像 LIME 中，用二值向量 x_m ∈ {0, 1} 表示第 m 个超像素是保留还是被涂灰删除。",
    "tip": "相比逐像素扰动，超像素更符合人类视觉语义，也大大减少了采样维度。"
  },
  "activation-maximization": {
    "en": "Activation Maximization",
    "zh": "激活最大化",
    "def": "全局解释方法：固定已训练好的分类器参数，反过来对输入图像 x 做梯度上升，寻找令目标类别概率 y_i 最大的输入 x* = argmax_x y_i。为防产出无意义噪点，需加先验正则项 R(x) 或通过生成器约束 x = G(z)。",
    "tip": "对比对抗攻击：两者都是固定参数 θ 优化输入 x，但目的完全不同！"
  },
  "network-pruning": {
    "en": "Network Pruning",
    "zh": "网络剪枝",
    "def": "利用深度网络高度过参数化的特性，评估权重（如 L1/L2 范数）或神经元（非零激活次数）的重要性，移除冗余部分后再 Fine-tune 恢复精度，并循环迭代直到模型足够小。",
    "tip": "实战要点：每次不能剪太狠（否则微调救不回来）；Neuron Pruning 比 Weight Pruning 保持矩阵规则，更易在 GPU 上真正加速。"
  },
  "lottery-ticket": {
    "en": "Lottery Ticket Hypothesis",
    "zh": "彩票假说",
    "def": "解释为何要“先训大模型再剪枝”而不直接从小模型训起：大网络就像一次买了成千上万张彩票（随机子网络初始化），剪枝帮你找到了那张中奖的子网络结构及其原始幸运初始化权重；若把剪出的小结构重新随机初始化再训，效果反而变差。",
    "tip": "对应课件 P34 经典 Drake 表情包图：Original init ✅，Random init again ❌！"
  },
  "knowledge-distillation": {
    "en": "Knowledge Distillation (KD)",
    "zh": "知识蒸馏",
    "def": "师生框架模型压缩：先训练一个强大的大网络（Teacher Net），再让轻巧的小网络（Student Net）通过最小化交叉熵去拟合 Teacher 输出的软概率分布，从而学到类别间相似性等“暗知识”（如手写‘1’像‘7’而不像‘8’）。",
    "tip": "Teacher 甚至可以是多个大模型的集成（Ensemble），让学生网络“以一敌多”。"
  },
  "temperature-softmax": {
    "en": "Temperature Softmax",
    "zh": "带温度系数 T 的 Softmax",
    "def": "在知识蒸馏中把 logits 先除以温度 T 再过 Softmax：y'_i = exp(y_i / T) / Σ_j exp(y_j / T)。当 T > 1 时分布变得更平缓，把原本趋近 0 的非目标类别概率凸显出来，方便 Student 学习。",
    "tip": "课件 P36 原例：[100, 10, 1] 在 T=1 时变 [1, 0, 0]；在 T=100 时软化为 [0.56, 0.23, 0.21]！"
  },
  "quantization": {
    "en": "Parameter Quantization",
    "zh": "参数量化",
    "def": "降低存储每个参数所需的比特数（如 32-bit 浮点降到 8-bit 甚至 1-bit 二值网络）。进阶技术包括权重聚类（Weight Clustering，共享聚类中心查表）与霍夫曼编码（高频聚类用更短比特表示）。",
    "tip": "如把 16 个浮点权重聚成 4 类，每个权重只需存 2-bit 索引 + 4 格查表！"
  },
  "low-rank-approximation": {
    "en": "Low-Rank Approximation",
    "zh": "低秩分解近似",
    "def": "在架构设计中，把一个大的全连接权重矩阵 W (M×N) 近似分解为两个瘦长矩阵乘积 U (M×K) 与 V (K×N)（其中 K ≪ M, N），使参数量从 M·N 骤降至 K(M+N)。",
    "tip": "等价于在原线性层中间插入一个宽度为 K 的无激活瓶颈层（Bottleneck）。"
  },
  "depthwise-separable-conv": {
    "en": "Depthwise Separable Convolution",
    "zh": "深度可分离卷积",
    "def": "MobileNet 等轻量化 CNN 的核心积木，将标准卷积拆成两步：① Depthwise Conv（每个通道独立做 k×k 空间卷积，通道间不交互，参数 k²·I）；② Pointwise Conv（用 O 个 1×1 卷积融合通道信息，参数 I·O）。",
    "tip": "必背参数比值公式：(k²I + IO) / (k²IO) = 1/O + 1/k²！3×3 卷积大约能省下近 9 倍参数！"
  },
  "dynamic-computation": {
    "en": "Dynamic Computation",
    "zh": "动态计算（自适应深度/宽度）",
    "def": "让神经网络根据设备电量、算力预算或样本难易程度动态调整计算量（如 Dynamic Depth / MSDNet 在中间层挂额外分类出口，低电量或简单样本提前退出，联合损失 L = e_1 + e_2 + … + e_L）。",
    "tip": "手机满电跑全层保精度，低电量从浅层提前“下车”省电！"
  },
  "adversarial-attack": {
    "en": "Adversarial Attack",
    "zh": "对抗攻击",
    "def": "向原始输入 x⁰ 叠加人眼几乎无法察觉的微小恶意扰动 Δx（满足 d(x⁰, x') ≤ ε），诱使深度神经网络以极高置信度做出荒谬的错误预测（如把虎斑猫以 100% 置信度认成海星）。",
    "tip": "成因不是模型太弱，而是高维输入空间中存在沿特定方向的极窄“悬崖”，微小移动即可跨越决策边界。"
  },
  "targeted-nontargeted": {
    "en": "Targeted vs. Non-targeted Attack",
    "zh": "定向攻击 vs. 非定向攻击",
    "def": "Non-targeted Attack 只求模型别判成真类（最小化 L(x') = -C(y', y^true)）；Targeted Attack 进一步要求模型必须判成攻击者指定的假类 y^false（最小化 L(x') = -C(y', y^true) + C(y', y^false)）。",
    "tip": "核心机制与训练恰恰相反：训练固定 x 调参数 θ，攻击固定 θ 调输入 x'！"
  },
  "linf-l2-norm": {
    "en": "L2-norm vs. L∞-norm Constraint",
    "zh": "L2 范数与无穷范数隐蔽约束",
    "def": "约束扰动 Δx 不被人眼察觉的两种距离度量：L2 范数约束所有像素变化平方和；L∞ 范数约束“单个像素最大改变量” max_i |Δx_i| ≤ ε。同样的 L2，把变化分散到所有像素（小 L∞）远比全改在一个像素上（大 L∞）更隐蔽。",
    "tip": "几何投影 fix(x^t)：L2 对应拉回圆球表面，L∞ 对应拉回正方体（超立方体）边界！"
  },
  "fgsm": {
    "en": "FGSM (Fast Gradient Sign Method)",
    "zh": "快速梯度符号法",
    "def": "最经典的单步白盒对抗攻击算法（Goodfellow et al., 2015）：只取损失对输入梯度的正负号（sign），沿着让损失剧增的方向一次性跨出步长 ε，即 x' = x⁰ - ε · sign(∇_x L_attack(x⁰))。",
    "tip": "天生严格满足 L∞ 范数约束 ||x' - x⁰||_∞ ≤ ε，计算极快。"
  },
  "black-box-attack": {
    "en": "Black-Box Attack & Proxy Network",
    "zh": "黑盒攻击与代理网络",
    "def": "即便攻击者看不到目标模型的内部参数 θ（如商业在线 API），也可以利用同源数据或查询 API 获得的输入输出对，自己训练一个代理网络（Proxy Network），在代理网络上白盒生成对抗样本，凭借“对抗迁移性”依然能攻破原黑盒模型。",
    "tip": "打破幻想：隐藏模型参数并不能真正保证 AI 安全！"
  },
  "passive-defense": {
    "en": "Passive Defense",
    "zh": "被动防御",
    "def": "不修改原模型参数，在模型前端外加过滤器（如高斯平滑 Smoothing、图像压缩、推理期随机化缩放裁剪）来削弱高精度的对抗噪声信号，或做异常检测拦截攻击样本。",
    "tip": "局限：一旦攻击者知道你加了什么平滑滤波器，就可以将其纳入梯度计算发起自适应攻击（Adaptive Attack）。"
  },
  "proactive-defense": {
    "en": "Proactive Defense (Adversarial Training)",
    "zh": "主动防御（对抗训练）",
    "def": "核心精神“找出漏洞、补起来”：在每轮训练迭代中，先用攻击算法为训练样本现场生成对抗样本 x̃，打上原本正确的标签 ŷ 组成新数据集 X'，再拿来更新模型（动态数据增强），从而把决策边界的窄悬崖填平。",
    "tip": "注意：普通权重正则化、Dropout 和模型集成都防不住对抗攻击；对抗训练需每轮重新找新漏洞，但仍难以防御未知的新型攻击算法。"
  },
  "dimension-reduction": {
    "en": "Dimension Reduction",
    "zh": "降维（化繁为简）",
    "def": "把看似很高维的原始数据向量 x（如 28×28=784 维的图像像素）映射到真正决定其变化的低维向量 z（如旋转角度、笔画粗细），去除冗余并保留核心结构。",
    "tip": "无监督学习的两大分支之一：降维（化繁为简）与生成（无中生有）。"
  },
  "manifold-learning": {
    "en": "Manifold Learning",
    "zh": "流形学习",
    "def": "假设高维空间中的数据点实际分布在一个弯曲的低维曲面（流形）上；在局部小邻域内欧氏距离近似成立，但全局必须沿曲面测地线展开，不能粗暴线性拍扁。",
    "tip": "经典类比：地球是三维球面，但在你脚下的小操场里看起来像二维平面。"
  },
  "lle": {
    "en": "Locally Linear Embedding (LLE)",
    "zh": "局部线性嵌入",
    "def": "两步非线性降维算法：① 在高维空间用 K 个近邻的线性组合重建每个点并求权重 w_ij；② 固定 w_ij 不变，在低维空间求解使同样线性重建误差最小的坐标 z_i。",
    "tip": "口诀：局部保权重，全局展流形；对近邻数 K 非常敏感（K 过小断裂，过大退化为线性）。"
  },
  "laplacian-eigenmaps": {
    "en": "Laplacian Eigenmaps",
    "zh": "拉普拉斯特征映射",
    "def": "基于图的非线性降维方法：先将数据构造成相似度加权图，再用图拉普拉斯矩阵 L=D-W 最小化相邻节点在低维空间的距离平方和 zᵀLz，其解对应 L 的最小非零特征向量。",
    "tip": "必须加约束 Span{z_1,...,z_N}=R^M，否则会出现 z_i=0 的全零平凡解。"
  },
  "tsne": {
    "en": "t-SNE (t-Distributed Stochastic Neighbor Embedding)",
    "zh": "t分布随机邻域嵌入",
    "def": "将高维距离转为高斯概率分布 P，低维距离转为重尾 t 分布 Q，通过最小化 KL(P||Q) 调整低维坐标。重尾特性强力拉开原本不同类的簇，是最经典的二维可视化算法。",
    "tip": "致命局限：非参数映射，无法直接推广到新样本，且 O(N²) 较慢。"
  },
  "kl-divergence": {
    "en": "Kullback-Leibler (KL) Divergence",
    "zh": "KL 散度（相对熵）",
    "def": "衡量两个概率分布 P 与 Q 差异的非对称指标：KL(P||Q) = Σ P log(P/Q) ≥ 0，当且仅当 P=Q 时取 0。",
    "tip": "在 t-SNE 中拉近高/低维邻域分布；在 VAE 中强迫每个样本的编码分布向标准正态 N(0,I) 看齐。"
  },
  "crowding-problem": {
    "en": "Crowding Problem",
    "zh": "拥挤问题",
    "def": "把高维空间降到 2D/3D 时，中等距离的容积急剧缩小，若低维仍用轻尾高斯分布（SNE），不同类别的点会被硬挤到一起坍缩重叠。t-SNE 用重尾 t 分布迫使它们推得更远来化解。",
    "tip": "理解 t-SNE 为什么非要换掉 SNE 的高斯核，就是抓住了核心考点！"
  },
  "umap": {
    "en": "UMAP (Uniform Manifold Approximation and Projection)",
    "zh": "均匀流形逼近与投影",
    "def": "基于流形与拓扑的新一代非线性降维：去掉全局归一化分母、引入局部最近邻距离 ρ_i、并用带排斥项的交叉熵（CE）替代 KL 散度，比 t-SNE 更快、全局结构保持更好、且支持任意维度。",
    "tip": "CE 比 KL 多出的 (1-P)log((1-P)/(1-Q)) 项提供了明确的远点排斥力。"
  },
  "latent-space": {
    "en": "Latent Space / Latent Code",
    "zh": "隐空间 / 潜在编码",
    "def": "编码器提取出的低维压缩向量空间（Embedding）。好的隐空间不仅紧凑，还应具备连续性（插值有意义）与可解释性（不同维度对应不同语义属性）。",
    "tip": "AE、VAE、VQ-VAE 的核心区别全在于如何塑造这个隐空间！"
  },
  "feature-disentanglement": {
    "en": "Feature Disentanglement",
    "zh": "特征解耦",
    "def": "让隐向量的不同维度各自独立控制互不干扰的语义因子（例如语音变声中把“说了什么内容”与“谁的音色”拆开，互换音色维度即可实现 Voice Conversion）。",
    "tip": "对应课件 P27–P28 的语音变声案例：留住内容向量，换上另一个人的说话人向量。"
  },
  "vae": {
    "en": "Variational Auto-Encoder (VAE)",
    "zh": "变分自编码器",
    "def": "将编码器输出改为概率分布参数（均值 m 与对数方差 σ），采样隐变量喂给解码器重建，并用 KL 散度把所有样本的隐分布约束在标准正态 N(0,I) 附近，使隐空间连续可采样生成。",
    "tip": "损失 = 重建误差 + KL 散度正则项，两者博弈平衡“画得像”与“空间连续”。"
  },
  "reparameterization-trick": {
    "en": "Reparameterization Trick",
    "zh": "重参数化技巧",
    "def": "随机采样操作无法直接反向传播梯度，于是把采样改写为确定性函数加外部标准正态噪声：c_i = exp(σ_i)·e_i + m_i（e_i ~ N(0,1)），使梯度能顺畅流回编码器的 m_i 和 σ_i。",
    "tip": "期末高频考点：没有重参数化技巧，VAE 的编码器根本无法用反向传播训练！"
  },
  "elbo": {
    "en": "Evidence Lower Bound (ELBO)",
    "zh": "证据下界",
    "def": "直接最大化观测数据的对数似然 log P(x) 难以积分求解，利用 KL(q(z|x)||P(z|x)) ≥ 0 推导出其下界 L_b = E_q[log P(x|z)] - KL(q(z|x)||P(z))，最大化 ELBO 恰好等价于 VAE 训练目标。",
    "tip": "第一项对应重建精度，第二项对应隐分布向先验 N(0,I) 对齐。"
  },
  "vq-vae": {
    "en": "Vector Quantized VAE (VQ-VAE)",
    "zh": "矢量量化变分自编码器",
    "def": "针对连续 VAE 易因多模态重叠求平均而生成“模糊图像”的痛点，引入有限大小的离散码本（Codebook），将编码器输出硬映射到最近邻码本向量，实现清晰重建与离散 Token 化。",
    "tip": "课件名言：左胡须猫→#37，右胡须猫→#89，硬分配拒绝糊成一团！"
  },
  "codebook": {
    "en": "Codebook",
    "zh": "离散码本",
    "def": "VQ-VAE 中由 K 个可学习的 D 维嵌入向量 {e_1,...,e_K} 组成的词典表。每个连续特征向量通过最近邻搜索（argmin L2 距离）替换为表中的对应词条。",
    "tip": "码本向量通过 Codebook Loss ||sg[z] - z_q||² 向编码器输出靠拢更新。"
  },
  "straight-through-estimator": {
    "en": "Straight-Through Estimator (STE)",
    "zh": "直通估计器",
    "def": "由于 VQ-VAE 的 argmin 最近邻查找不可微导致梯度断裂，前向传播用离散的 z_q，反向传播直接把 z_q 的梯度原封不动抄给连续的 z，代码写作 z_q = z + (z_q - z).detach()。",
    "tip": "数学写法 z + sg[z_q - z]：前向值等于 z_q，对 z 求导恒等于 1！"
  },
  "pretext-task": {
    "en": "Pretext Task",
    "zh": "代理任务（前置任务）",
    "def": "自监督预训练阶段人为设计的“出题方式”，例如文本填空（MLM）、图像旋转角度预测、拼图上下文预测、75% 像素块掩码重建等，目的是逼迫编码器学懂深层语义。",
    "tip": "代理任务本身通常不是最终目的，学出来的 Encoder 权重才是宝藏。"
  },
  "downstream-task": {
    "en": "Downstream Task",
    "zh": "下游任务",
    "def": "预训练完成后真正关心的实际应用任务（如图像分类、目标检测、语义分割、语音识别、情感分析），通常只需少量标注数据进行 Linear Probe 或 Fine-tune。",
    "tip": "评价自监督模型好坏的金标准：在各类下游任务上的迁移表现！"
  },
  "mae": {
    "en": "Masked Autoencoder (MAE)",
    "zh": "掩码自编码器",
    "def": "何恺明团队提出的视觉自监督里程碑：随机遮盖高达 75% 的图像 Patch，重载 ViT 编码器仅处理剩下的 25% 可见块，轻量解码器（约 10% 算力）拼接 Mask Token 重建原图像素。",
    "tip": "三大考点：Transformer 全局视野、75% 高遮蔽去像素冗余、非对称编解码 3×+ 提速。"
  },
  "contrastive-learning": {
    "en": "Contrastive Learning",
    "zh": "对比学习",
    "def": "不直接生成高维像素细节，而是通过“拉近正样本对（同一图像的不同数据增强视角）、推远负样本对（其他无关图像）”在特征空间学习高度判别性的表征。",
    "tip": "核心命门：如何构造一个“又大（数量多）又稳（特征一致）”的负样本字典！"
  },
  "simclr": {
    "en": "SimCLR",
    "zh": "简单视觉对比学习框架",
    "def": "通过强数据增强（随机裁剪、色彩抖动、高斯模糊）构造正样本对，共享 Encoder + 非线性 MLP 投影头，直接拿当前 Batch 内其余样本做负样本。",
    "tip": "评价：“稳但不全”——负样本实时同步编码一致性极佳，但需要极大 Batch Size（如 4096/8192）烧显存。"
  },
  "memory-bank": {
    "en": "Memory Bank (InstDisc)",
    "zh": "记忆库",
    "def": "把整个数据集（如 ImageNet 128 万张图）的所有样本特征存在一张大表里，每次训练随机抽样充当负样本，无需大 Batch 也能拥有海量负样本。",
    "tip": "评价：“全但不稳”——特征是很多步之前旧编码器算的，更新极慢，一致性很差。"
  },
  "moco": {
    "en": "Momentum Contrast (MoCo)",
    "zh": "动量对比学习",
    "def": "通过两大创新破解对比学习字典矛盾：① 维护先进先出 FIFO 队列（解耦字典大小 65536 与 Batch Size）；② 用动量更新（m=0.999）缓慢演化的 Key Encoder 保证队列特征稳定一致。",
    "tip": "评价：“全且稳”——在 7 个下游视觉任务上首次全面超越有监督预训练！"
  },
  "infonce": {
    "en": "InfoNCE Loss",
    "zh": "信息噪声对比估计损失",
    "def": "对比学习最核心的损失函数，形式上等价于带温度缩放的 (K+1) 类交叉熵：把正样本对相似度放在分子，1 个正样本 + K 个负样本的指数和放在分母。",
    "tip": "可直觉理解为“从 1 个真身和 K 个冒牌货里把真身认出来”的多分类题。"
  },
  "temperature-scaling": {
    "en": "Temperature Scaling (T / τ)",
    "zh": "温度系数缩放",
    "def": "在 Softmax 前把相似度打分除以温度 T：T 越小分布越尖锐，模型越聚焦惩罚最像正样本的“困难负样本”；T 越大分布越平滑，梯度变温和但区分度下降。",
    "tip": "对应课件 P27 手算：y=[100,10,1] 时 T=1 几乎全给第 1 项，T=100 变成 [0.56,0.23,0.21]。"
  },
  "hard-negatives": {
    "en": "Hard Negatives",
    "zh": "困难负样本",
    "def": "与锚点样本外观相似但实际属于不同类别的负样本（如拿老虎/豹子做猫的负样本）。太简单的负样本（蓝天）学不到东西，太像的（另一只橘猫）又会误伤同类语义。",
    "tip": "课件 P36 名言：The negative examples should be hard enough, but cannot be too hard."
  },
  "representation-collapse": {
    "en": "Representation Collapse",
    "zh": "表征坍塌",
    "def": "如果没有负样本推力，只让两个正样本视角输出越近越好，神经网络会偷懒学会“不管输入什么图都输出全 0 或同一常数向量”，损失直接为 0 但特征彻底报废。",
    "tip": "所有无负样本自监督方法（BYOL、SimSiam、VICReg）的头号大敌！"
  },
  "bootstrapping-ssl": {
    "en": "Bootstrapping (Self-Supervised)",
    "zh": "自举法（无负样本自监督）",
    "def": "无需负样本对，而是让 Student 分支额外接一个 Predictor 去预测 Teacher 分支的输出，并阻止梯度传回 Teacher（Stop-Gradient + 动量更新或参数拷贝），以不对称结构避免坍塌。",
    "tip": "代表作：BYOL、SimSiam、语音/多模态的 Data2vec。"
  },
  "byol": {
    "en": "BYOL (Bootstrap Your Own Latent)",
    "zh": "自举潜在表征",
    "def": "Online（学生）网络带 Predictor 经梯度更新，Target（教师）网络不接收梯度而是按 θ ← λθ + (1-λ)θ' 滑动平均跟随学生，彻底摆脱大 Batch 与负样本字典依赖。",
    "tip": "常考理解：可看作动态演化的知识蒸馏（Student 不断变强并反哺 Teacher）。"
  },
  "stop-gradient": {
    "en": "Stop-Gradient",
    "zh": "梯度截断",
    "def": "在计算图中阻断某一分支的反向传播梯度（PyTorch 中用 .detach() 或 torch.no_grad()），在 VQ-VAE、MoCo、BYOL/SimSiam 和 Mean Teacher 中均起关键防坍塌/防漂移作用。",
    "tip": "贯穿 Chap 11–13 的工程与理论核心积木！"
  },
  "vicreg": {
    "en": "VICReg (Variance-Invariance-Covariance Regularization)",
    "zh": "方差-不变性-协方差正则化",
    "def": "用三项显式正则完全替代负样本和动量网络：① Invariance 拉近正样本对；② Variance 强迫每个特征维度在 Batch 内方差大于阈值防坍塌；③ Covariance 令不同维度协方差趋近 0 去冗余。",
    "tip": "与 Barlow Twins 同属“显式正则防坍塌”流派，逻辑最直白透明！"
  },
  "semi-supervised-learning": {
    "en": "Semi-Supervised Learning",
    "zh": "半监督学习",
    "def": "同时利用少量有标签数据 R 和海量无标签数据 U（通常 U ≫ R）联合训练模型。核心直觉：无标签数据的分布形状能帮我们看清决策边界该画在低密度缝隙里。",
    "tip": "三大支柱：一致性正则化、伪标签（自训练）、流形平滑与图方法。"
  },
  "smoothness-assumption": {
    "en": "Smoothness Assumption",
    "zh": "平滑假设",
    "def": "如果两个样本点在高密度数据区域彼此非常接近（或沿高密度路径相连），那么它们对应的输出标签也应当相似或相同。",
    "tip": "半监督学习三大基本前提之一（平滑假设、聚类假设、流形假设）。"
  },
  "cluster-assumption": {
    "en": "Cluster Assumption (Low-Density Separation)",
    "zh": "聚类假设（低密度分离）",
    "def": "位于同一个高密度集群中的样本大概率属于同一类别，因此最优分类决策边界应该穿过样本稀疏的低密度区域，绝不该拦腰切开一个密集簇。",
    "tip": "一致性正则化与熵最小化本质上都是在把决策边界推入低密度缝隙！"
  },
  "consistency-regularization": {
    "en": "Consistency Regularization",
    "zh": "一致性正则化",
    "def": "对同一个无标签样本施加不同随机扰动（数据增强、Dropout 或隐空间噪声）后，模型给出的预测应当保持一致（最小化两次预测的 MSE），从而逼迫模型学到平滑稳健的边界。",
    "tip": "演进主线：π-Model → Temporal Ensembling → Mean Teacher → CCT / CAC。"
  },
  "pi-model": {
    "en": "π-Model",
    "zh": "π 模型",
    "def": "最基础的一致性正则模型：对同一输入做两次独立的随机增强和 Dropout 前向传播得到 z1 和 z2，有标签样本算交叉熵，所有样本算 MSE(z1, z2)。",
    "tip": "缺点：每个样本需前向两次速度慢，且直接拿当前单次带噪预测互比，训练不够稳定。"
  },
  "temporal-ensembling": {
    "en": "Temporal Ensembling",
    "zh": "时间集成",
    "def": "为每个训练样本维护一张历史预测的指数移动平均（EMA）表 Z^t = βZ^{t-1} + (1-β)z^t，每轮只需一次前向传播，拿当前预测与历史集成均值对比，更快更稳。",
    "tip": "局限：需存全量样本预测表占内存，且每个 Epoch 才更新一次，对大数据集响应慢（治标不治本）。"
  },
  "ema": {
    "en": "Exponential Moving Average (EMA)",
    "zh": "指数移动平均",
    "def": "一种给历史状态加权衰减的平滑更新公式：V_t = β·V_{t-1} + (1-β)·v_t。β 越接近 1 越稳越慢，β 越小更新越快但波动大。",
    "tip": "在 MoCo、BYOL、Temporal Ensembling、Mean Teacher 中反复出现的黄金平滑器！"
  },
  "mean-teacher": {
    "en": "Mean Teacher",
    "zh": "平均教师模型",
    "def": "不对预测结果做 EMA，而是每个训练 Step 直接对 Student 的网络权重 θ 做 EMA 得到 Teacher 权重 θ'，让 Student 输出向更稳定的 Teacher 输出靠拢。",
    "tip": "课件开车类比：TE 是平均车辙轨迹（治标），Mean Teacher 是稳定方向盘角度和油门（治本）！"
  },
  "pseudo-labeling": {
    "en": "Pseudo-Labeling (Self-Training)",
    "zh": "伪标签（自训练）",
    "def": "先用有标签数据训出初始模型，对无标签数据预测并挑选高置信度样本打上“伪标签”并入训练集反复迭代。分类任务必须用 Hard Label（One-Hot），用 Soft Label 会导致零梯度失效！",
    "tip": "最大隐患：低质量错误伪标签被当成真答案反复学习，引发确认偏差（错误雪崩）。"
  },
  "entropy-minimization": {
    "en": "Entropy Minimization",
    "zh": "熵最小化正则",
    "def": "将无标签预测分布的信息熵 E(y^u) = -Σ y^u_m ln(y^u_m) 作为正则惩罚项加入总损失，强迫模型对无标签样本给出高度集中（低熵、自信）的预测，等效于连续版的 Hard 伪标签。",
    "tip": "分布越尖锐熵越接近 0（好）；均匀分布 [1/5,...,1/5] 熵最大 ln5（坏）。"
  },
  "confirmation-bias": {
    "en": "Confirmation Bias",
    "zh": "确认偏差（错误累积）",
    "def": "在伪标签或自训练中，如果初始模型对某类难样本预测错误却以高置信度生成了错误伪标签，后续迭代会不断强化这个错误，导致越学越偏。",
    "tip": "改进手段：互学习（CNN+Transformer 互为伪标签）、置信度库 AEL、助教隔离 GTA-Seg。"
  },
  "gta-seg": {
    "en": "GTA-Seg (Gentle Teaching Assistant)",
    "zh": "温和助教半监督分割框架",
    "def": "在 Teacher 与 Student 之间增设“助教（TA）”缓冲：先由 TA 吸收可能带噪的伪标签，但只把 TA 的特征提取器权重通过 EMA 温柔传给 Student，保护 Student 的预测头只学干净真实标签。",
    "tip": "2023 年解决低质量伪标签污染 Student 预测头的巧妙三角色架构。"
  },
  "label-propagation": {
    "en": "Graph Label Propagation",
    "zh": "图标签传播",
    "def": "先用高斯核相似度与 KNN/ε-邻域把所有有/无标签样本连成加权图，让已知标签像水波一样沿着高权重边（高密度路径）扩散到无标签节点，并用图平滑项 S = yᵀLy 正则化神经网络。",
    "tip": "能完美沿着“双月牙 / 旋转风车”等弯曲流形传递标签！"
  },
  "diffusion-model": {
    "en": "Diffusion Model / DDPM",
    "zh": "扩散概率模型",
    "def": "一类先通过前向过程逐步给真实样本叠加高斯噪声直至变成纯噪声、再训练神经网络在反向过程一步步把噪声剥离以生成高清数据的生成模型。",
    "tip": "代表应用：DALL·E 2、Imagen、Stable Diffusion、WaveGrad。"
  },
  "forward-process": {
    "en": "Forward Process (Diffusion)",
    "zh": "前向加噪过程（Q 分布）",
    "def": "不含任何可学习参数的固定过程：每一步按预定方差调度 β_t 保留 √(1-β_t) 倍旧图并掺入 √β_t 倍高斯噪声，最终将任意图像破坏成标准正态噪声 N(0, I)。",
    "tip": "核心性质：可用累积系数 ᾱ_t 从 x_0 一步直达任意时刻 x_t。"
  },
  "reverse-process": {
    "en": "Reverse Process (Denoising)",
    "zh": "反向去噪过程（P 分布）",
    "def": "从纯高斯噪声 x_T 出发，利用训练好的神经网络 ε_θ(x_t, t) 逐帧预测并剥离噪声，逐步恢复出清晰图像 x_0 的采样生成过程。",
    "tip": "注意：每步不能只减噪声，DDPM 还要按方差项 σ_t z 补回随机性。"
  },
  "variance-collapse": {
    "en": "Variance Collapse",
    "zh": "方差丢失（分布坍塌）",
    "def": "生成过程中如果只保留条件分布的均值（确定性减噪声）而丢弃方差项，会让本来宽广的多样分布坍缩成单调平均点，导致图像糊成一片。",
    "tip": "这就是课件 P7/P8 中 DDPM 设 σ_t=0 会变成纯肉色方块的原因。"
  },
  "ddim": {
    "en": "DDIM (Denoising Diffusion Implicit Models)",
    "zh": "去噪扩散隐式模型",
    "def": "打破 DDPM 相邻时间步马尔科夫链限制的加速采样框架：只要保证每步边缘分布 q(x_t|x_0) 不变，就能沿用原 DDPM 权重实现跳步采样（如 20–50 步），且 σ_t=0 时路径完全确定。",
    "tip": "训练过程与 DDPM 完全一样，仅替换测试采样公式。"
  },
  "marginal-distribution": {
    "en": "Marginal Distribution Consistency",
    "zh": "边缘分布一致性",
    "def": "DDIM 得以跳步的核心数学条件：即使去掉相邻步的马尔科夫约束，只要任意时刻 t 对 x_0 的边缘分布始终满足 N(√ᾱ_t x_0, (1-ᾱ_t)I)，模型在任意 t 就都能直接指向 x_0。",
    "tip": "课件比喻：漫长迷雾中任意时刻手里都有指向终点 x_0 的指南针。"
  },
  "deterministic-sampling": {
    "en": "Deterministic Sampling",
    "zh": "确定性采样",
    "def": "在 DDIM 中令随机项方差 σ_t = 0，去掉掷骰子噪声后，只要初始噪声 x_T 固定，生成的图像 x_0 就唯一确定且依然清晰（因为噪声能量已补进确定性项）。",
    "tip": "这也是为什么 DDIM 支持语义插值和图像编辑（Inversion）。"
  },
  "rectified-flow": {
    "en": "Rectified Flow / Consistency Models",
    "zh": "流拉直 / 一致性模型",
    "def": "为了突破 DDIM 采样路径弯曲导致无法一步直达的限制，通过重新设计前向-反向轨迹把弯曲曲线拉直（Rectified Flow），或直接约束轨迹上任意点映射到同一起点（Consistency Models），实现 1–4 步极速生成。",
    "tip": "另一条单步路线是结合 GAN 或 SDS Loss 直接拟合单步跨度（如 SDXL-Turbo）。"
  },
  "mask-predict": {
    "en": "Mask-Predict / MaskGIT",
    "zh": "掩码迭代预测（离散扩散）",
    "def": "先把图像或文本离散化成 Token，生成时从全部被遮罩（Masked）的状态开始，用双向 Transformer 并行预测并保留最确定的部分 Token，迭代几轮逐步揭晓全貌。",
    "tip": "比逐像素连续加噪更快（仅约 8 步），且天然适配离散文本与 VQ Token。"
  }
};
