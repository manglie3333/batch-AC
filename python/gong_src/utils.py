# ============================================================================
# 提供二元域线性代数工具。
# ============================================================================






import numpy as np
from collections import deque


def bin2int(arr):
    if len(arr) == 0: return None                                                           # 空二进制向量没有对应整数。
    return int(''.join([str(x) for x in arr]), 2)


def int2bin(num, len_):
    assert num >= 0,  "Input integer should be non-negative"                                # 二进制转换只接受非负整数。
    assert len_ >= 0,  "width should be non-negative"                                       # 二进制向量宽度不能为负。

    bin_ = format(num, f'0{len_}b')                                                         # 把整数补齐成指定宽度的二进制字符串。
    binary_vals = [int(x) for x in bin_[-len_:]] if len_ else []                            # 转成 0/1 列表，作为 GF(2) 向量。
    return binary_vals


def alist2mat(alist, verbose=True):                                                         # 把 alist 图结构转换成 LDPC 校验矩阵。


    assert len(alist)>4, "Invalid alist format."

    n = alist[0][0]                                                                         # alist 中记录的变量节点数，也就是校验矩阵列数。
    m = alist[0][1]                                                                         # alist 中记录的校验节点数，也就是校验矩阵行数。
    v_max = alist[1][0]                                                                     # 变量节点最大度数，用来校验 alist 格式。
    c_max = alist[1][1]                                                                     # 校验节点最大度数，用来校验 alist 格式。
    k = n - m                                                                               # 码的自由变量数量，等于列数减校验数。
    coderate = k / n                                                                        # 根据 alist 尺寸估计码率。

    vn_profile = alist[2]                                                                   # 每个变量节点连接的校验节点数量。
    cn_profile = alist[3]                                                                   # 每个校验节点连接的变量节点数量。


    assert np.sum(vn_profile)==np.sum(cn_profile), "Invalid alist format."                  # 校验变量节点和校验节点视角的边数是否一致。
    assert np.max(vn_profile)==v_max, "Invalid alist format."                               # 校验变量节点最大度数是否符合 alist 头信息。
    assert np.max(cn_profile)==c_max, "Invalid alist format."                               # 校验校验节点最大度数是否符合 alist 头信息。

    if len(alist)==len(vn_profile)+4:
        print("Note: .alist does not contain (redundant) CN perspective.")
        print("Recovering parity-check matrix from VN only.")
        print("Please verify the correctness of the results manually.")
        vn_only = True                                                                      # alist 只提供变量节点视角，后面用它恢复校验矩阵。
    else:
        assert len(alist)==len(vn_profile) + len(cn_profile) + 4, \
                                                "Invalid alist format."
        vn_only = False                                                                     # alist 同时提供校验节点视角，可用于交叉验证矩阵。

    pcm = np.zeros((m,n))                                                                   # 初始化 LDPC 校验矩阵。
    num_edges = 0                                                                           # 累计 Tanner 图中的边数。

    for idx_v in range(n):
        for idx_i in range(vn_profile[idx_v]):

            idx_c = alist[4+idx_v][idx_i]-1                                                 # 读取当前变量节点连接的校验节点编号。
            pcm[idx_c, idx_v] = 1                                                           # 在校验矩阵中写入一条变量到校验的边。
            num_edges += 1                                                                  # 累计 Tanner 图中的边数。


    if not vn_only:
        for idx_c in range(m):
            for idx_i in range(cn_profile[idx_c]):

                idx_v = alist[4+n+idx_c][idx_i]-1                                           # 读取当前校验节点连接的变量节点编号。
                assert pcm[idx_c, idx_v]==1                                                 # 用校验节点视角验证前面恢复出的矩阵边。

    if verbose:
        print("Number of variable nodes (columns): ", n)
        print("Number of check nodes (rows): ", m)
        print("Number of information bits per cw: ", k)
        print("Number edges: ", num_edges)
        print("Max. VN degree: ", v_max)
        print("Max. CN degree: ", c_max)
        print("VN degree: ", vn_profile)
        print("CN degree: ", cn_profile)

    return pcm, k, n, coderate

def load_alist(path):

    alist = []                                                                              # 准备保存从文件读取的 alist 每一行。
    with open(path, "r") as reader:

        for line in reader:
            l = []                                                                          # 暂存当前 alist 文本行解析出的整数。

            for word in line.split():
                l.append(int(word))
            if l:
                alist.append(l)

    return alist

def make_systematic(mat, is_pcm=False):                                                     # 通过 GF(2) 行列变换把矩阵整理成系统形式。

    m = mat.shape[0]                                                                        # 矩阵行数，通常对应校验数。
    n = mat.shape[1]                                                                        # 矩阵列数，通常对应变量或错误机制数。

    assert m<=n, "Invalid matrix dimensions."                                               # 系统化要求行数不超过列数。


    if is_pcm:
        c_node_deg = np.sum(mat, axis=0)                                                    # 统计每列度数，用来发现没有校验保护的变量。
        if np.any(c_node_deg==0):                                                           # 统计每列度数，用来发现没有校验保护的变量。
            warnings.warn("All-zero column in parity-check matrix detected. " \
                "It seems as if the code contains unprotected nodes.")

    mat = np.copy(mat)                                                                      # 复制矩阵，后续 GF(2) 消元不改动调用者输入。
    column_swaps = []                                                                       # 记录系统化过程中发生的列交换，便于还原变量顺序。


    mat = mat.astype(bool)                                                                  # 转成布尔矩阵，异或操作等价于 GF(2) 加法。


    for idx_c in range(m):
        success = False                                                                     # 标记当前主元列是否已经找到可用主元。

        for idx_r in range(idx_c,m):

            if mat[idx_r, idx_c]:
                mat[[idx_c, idx_r]] = mat[[idx_r, idx_c]]                                   # 交换行，把可用主元移到当前对角位置。
                success = True                                                              # 当前主元位置已成功建立。
                break



        if not success:
            for idx_cc in range(m, n):
                if mat[idx_c, idx_cc]:

                    mat[:,[idx_c, idx_cc]] = mat[:,[idx_cc, idx_c]]                         # 交换列，从右侧寻找可用主元来完成系统化。
                    column_swaps.append([idx_c, idx_cc])
                    success=True                                                            # 当前主元位置已成功建立。
                    break

        if not success:
            raise ValueError("Could not succeed; mat is not full rank?")


        for idx_r in range(idx_c+1, m):
            if mat[idx_r, idx_c]:
                mat[idx_r,:] ^= mat[idx_c,:]                                                # 用主元行消去同列的 1，执行 GF(2) 行消元。


    for idx_c in range(m-1, -1, -1):
        for idx_r in range(idx_c-1, -1, -1):
            if mat[idx_r, idx_c]:
                mat[idx_r,:] ^= mat[idx_c,:]                                                # 用主元行消去同列的 1，执行 GF(2) 行消元。


    assert np.array_equal(mat[:,:m], np.eye(m)), \
                            "Internal error, could not find systematic matrix."


    if is_pcm:
        im = np.copy(mat[:,:m])                                                             # 暂存单位阵部分，后面把 PCM 调整到约定列顺序。
        mat[:,:m] = mat[:,-m:]                                                              # 把右侧校验部分移到矩阵前部。
        mat[:,-m:] = im                                                                     # 把原单位阵部分放到矩阵尾部。

        for idx in range(m):
            column_swaps.append([idx, n-m+idx])


    mat = mat.astype(int)                                                                   # 转回 0/1 整数矩阵，便于后续编码或保存。
    return mat, column_swaps





def row_echelon(mat, reduced=False):                                                        # GF(2) 行阶梯化。

    m, n = np.shape(mat)                                                                    # 读取 GF(2) 矩阵尺寸。

    mat = np.copy(mat)                                                                      # 复制矩阵，后续 GF(2) 消元不改动调用者输入。

    mat = mat.astype(bool)                                                                  # 转成布尔矩阵，异或操作等价于 GF(2) 加法。
    transform = np.identity(m).astype(bool)                                                 # 初始化行变换矩阵，用来记录消元对原矩阵的作用。
    pivot_row = 0                                                                           # 从第 0 行开始寻找行阶梯形主元。
    pivot_cols = []                                                                         # 记录每个主元所在列，之后可用于求秩和核空间。


    for col in range(n):

        if not mat[pivot_row, col]:

            swap_row_index = pivot_row + np.argmax(mat[pivot_row:m, col])                   # 在当前列下方寻找可交换到主元行的 1。

            if mat[swap_row_index, col]:

                mat[[swap_row_index, pivot_row]] = mat[[pivot_row, swap_row_index]]         # 交换行，把找到的 1 移到当前主元行。

                transform[[swap_row_index, pivot_row]] = transform[[pivot_row, swap_row_index]] # 同步交换行变换矩阵，保持变换记录一致。

        if mat[pivot_row, col]:
            if not reduced:
                elimination_range = [k for k in range(pivot_row + 1, m)]                    # 非 reduced 模式只消去主元下方的 1。
            else:
                elimination_range = [k for k in range(m) if k != pivot_row]                 # reduced 模式消去主元列除自身外的所有 1。
            for idx_r in elimination_range:
                if mat[idx_r, col]:
                    mat[idx_r] ^= mat[pivot_row]                                            # 用主元行消去目标行当前列的 1。
                    transform[idx_r] ^= transform[pivot_row]                                # 同步更新行变换矩阵。
            pivot_row += 1                                                                  # 主元行下移，继续寻找下一列主元。
            pivot_cols.append(col)

        if pivot_row >= m:                                                                  # 所有行都已找到主元时结束消元。
            break

    rank = pivot_row                                                                        # 主元数量就是 GF(2) 矩阵秩。
    row_ech_form = mat.astype(int)                                                          # 得到 0/1 形式的行阶梯矩阵。

    return [row_ech_form, rank, transform.astype(int), pivot_cols]

def rank(mat):
    return row_echelon(mat)[1]

def kernel(mat):                                                                            # 计算核空间。

    transpose = mat.T                                                                       # 转置后对行空间消元，用来求原矩阵核空间。
    m, _ = transpose.shape                                                                  # 读取转置矩阵行数，用来切出核空间基。

    _, rank, transform, pivot_cols = row_echelon(transpose)                                 # 对转置矩阵消元，得到秩、行变换和主元列。
    ker = transform[rank:m]                                                                 # 行变换矩阵中非主元部分给出核空间基。
    return ker, rank, pivot_cols

def row_basis(mat):

    return mat[row_echelon(mat.T)[3]]

def compute_code_distance(mat, is_pcm=True, is_basis=False):                                # 用生成空间中最小汉明重量估计码距。
    gen = mat                                                                               # 默认把输入当作生成矩阵候选。
    if is_pcm:

        gen = kernel(mat)                                                                   # 如果输入是校验矩阵，先求它的核空间作为码字生成空间。
    if len(gen)==0: return np.inf                                                           # 没有非零生成向量时码距记为无穷大。
    cw = gen                                                                                # 候选码字集合从生成空间开始。
    if not is_basis:

        cw = row_basis(gen)                                                                 # 取行空间基，避免重复线性相关码字影响距离估计。
    return np.min(np.sum(cw, axis=1))                                                       # 码距估计为非零码字的最小汉明重量。

def inverse(mat):                                                                           # GF(2) 矩阵求逆。

    m, n = mat.shape                                                                        # 读取 GF(2) 矩阵尺寸。
    reduced_row_ech, rank, transform, _ = row_echelon(mat, reduced=True)                    # 通过 reduced 行阶梯化求逆所需的变换矩阵。
    if m == n and rank == m:                                                                # 满秩方阵可直接用行变换矩阵作为逆矩阵。

        return transform

    elif m > rank and n == rank:                                                            # 满列秩矩阵使用矩形情形的左逆形式。
        return reduced_row_ech.T @ transform % 2
    else:
        raise ValueError("This matrix is not invertible. Please provide either a full-rank square\
        matrix or a rectangular matrix with full column rank.")

def hopcroft_karp(adj, U, V):
    INF = float('inf')                                                                      # Hopcroft-Karp 中表示尚未到达的 BFS 距离。
    pair_U = {u: None for u in U}                                                           # 记录左侧节点当前匹配到的右侧节点。
    pair_V = {v: None for v in V}                                                           # 记录右侧节点当前匹配到的左侧节点。
    dist = {}                                                                               # 保存 BFS 分层距离。

    def bfs():

        queue = deque()                                                                     # BFS 队列，用于寻找增广路径层次图。
        for u in U:
            if pair_U[u] is None:
                dist[u] = 0                                                                 # 未匹配左侧节点作为增广路径起点。
                queue.append(u)
            else:
                dist[u] = INF                                                               # 已匹配左侧节点先标记为未访问。
        dist[None] = INF                                                                    # None 表示增广路径终点，初始不可达。

        while queue:
            u = queue.popleft()                                                             # 取出当前 BFS 层的左侧节点。
            if dist[u] < dist[None]:
                for v in adj.get(u, []):
                    pu = pair_V[v]                                                          # 记录右侧节点当前匹配到的左侧节点。
                    if pu is None:
                        dist[None] = dist[u] + 1                                            # 找到一条到未匹配右侧节点的增广路径。
                    elif dist[pu] == INF:                                                   # 只把尚未访问的匹配节点加入下一层 BFS。
                        dist[pu] = dist[u] + 1                                              # 把匹配边另一端加入下一层 BFS。
                        queue.append(pu)
        return dist[None] != INF                                                            # 返回本轮是否存在可增广路径。

    def dfs(u):

        if u is not None:
            for v in adj.get(u, []):
                pu = pair_V[v]                                                              # 记录右侧节点当前匹配到的左侧节点。
                if pu is None or (dist[pu] == dist[u] + 1 and dfs(pu)):                     # DFS 沿分层图寻找可增广路径。
                    pair_U[u] = v                                                           # 记录左侧节点当前匹配到的右侧节点。
                    pair_V[v] = u                                                           # 记录右侧节点当前匹配到的左侧节点。
                    return True
            dist[u] = INF                                                                   # 已匹配左侧节点先标记为未访问。
            return False
        return True

    matching = 0                                                                            # 累计找到的匹配边数量。

    while bfs():
        for u in U:
            if pair_U[u] is None and dfs(u):
                matching += 1                                                               # 成功增广一次，匹配规模加一。
    return {u: pair_U[u] for u in U if pair_U[u] is not None}


def edge_coloring_bipartite(adj_mat):

    num_row, num_col = adj_mat.shape                                                        # 把二分图邻接矩阵拆成左右两侧节点规模。
    U, V = list(range(num_row)), list(range(num_col))                                       # 构造二分图左右节点集合。

    adj = {u: [] for u in U}                                                                # 把邻接矩阵转换成 Hopcroft-Karp 使用的邻接表。
    for u, v in zip(*adj_mat.nonzero()):
        adj[u].append(v)


    Delta = max(np.max(adj_mat.sum(axis=0)), np.max(adj_mat.sum(axis=1)))                   # 二分图最大度数，也是边着色所需颜色数上界。


    color = {}                                                                              # 记录每条边被分配的颜色编号。
    current_adj = {u: list(neighs) for u, neighs in adj.items()}                            # 把邻接矩阵转换成 Hopcroft-Karp 使用的邻接表。
    num_colors = 0                                                                          # 累计当前已经使用的颜色数。
    color_dict = {}                                                                         # 按颜色编号保存对应的边集合。
    for i in range(Delta):
        color_dict[i] = []                                                                  # 按颜色编号保存对应的边集合。
    while any(current_adj[u] for u in U):
        num_colors += 1                                                                     # 累计当前已经使用的颜色数。

        M = hopcroft_karp(current_adj, U, V)                                                # 在剩余边中找一个最大匹配，作为同一颜色的一组不相邻边。

        for u, v in M.items():
            color[(u, v)] = num_colors                                                      # 累计当前已经使用的颜色数。
            color_dict[num_colors-1].append((u,v))
            current_adj[u].remove(v)
    return color_dict, num_colors
