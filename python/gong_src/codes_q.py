# ============================================================================
# 构造 CSS 码、双变量自行车码和逻辑算符。
# ============================================================================

import numpy as np
from functools import reduce
from scipy.sparse import identity, hstack, kron, csr_matrix
from .utils import row_echelon, rank, kernel, compute_code_distance, inverse, int2bin
from collections import deque



class css_code():                                                                           # CSS 量子码对象。

    def __init__(self, hx=np.array([[]]), hz=np.array([[]]), code_distance=np.nan, name=None, name_prefix="", check_css=False): # 构造 CSS 码的 X/Z 校验矩阵。

        self.hx = hx                                                                        # 构造 CSS 码的 X/Z 校验矩阵。
        self.hz = hz                                                                        # 构造 CSS 码的 X/Z 校验矩阵。

        self.lx = np.array([[]])                                                            # 初始化 logical X/Z 算符为空矩阵。
        self.lz = np.array([[]])                                                            # 初始化 logical X/Z 算符为空矩阵。

        self.N = np.nan                                                                     # 初始化量子码的长度、维数、距离或最大校验重量。
        self.K = np.nan                                                                     # 初始化量子码的长度、维数、距离或最大校验重量。
        self.D = code_distance                                                              # 初始化量子码的长度、维数、距离或最大校验重量。



        self.L = np.nan                                                                     # 保存 logical 矩阵 L，用于把错误预测投影到 observable。
        self.Q = np.nan                                                                     # 初始化量子码的长度、维数、距离或最大校验重量。

        _, nx = self.hx.shape
        _, nz = self.hz.shape

        assert nx == nz, "hx and hz should have equal number of columns!"                   # CSS 码要求 HX 与 HZ 作用在同一批物理比特上。
        assert nx != 0,  "number of variable nodes should not be zero!"
        if check_css:
            assert not np.any(hx @ hz.T % 2), "CSS constraint not satisfied"

        self.N = nx                                                                         # 物理比特数等于校验矩阵列数。

        self.hx_perp, self.rank_hx, self.pivot_hx = kernel(hx)                              # 构造 CSS 码的 X/Z 校验矩阵。
        self.hz_perp, self.rank_hz, self.pivot_hz = kernel(hz)                              # 构造 CSS 码的 X/Z 校验矩阵。
        self.hx_basis = self.hx[self.pivot_hx]                                              # 构造 CSS 码的 self.hx_basis 校验矩阵。
        self.hz_basis = self.hz[self.pivot_hz]                                              # 构造 CSS 码的 self.hz_basis 校验矩阵。
        self.K = self.N - self.rank_hx - self.rank_hz                                       # 根据物理比特数和两类稳定子秩计算逻辑比特数。

        self.compute_ldpc_params()
        self.compute_logicals()
        if code_distance is np.nan:
            dx = compute_code_distance(self.hx_perp, is_pcm=False, is_basis=True)           # 分别估计 X/Z logical 的最小重量。
            dz = compute_code_distance(self.hz_perp, is_pcm=False, is_basis=True)           # 分别估计 X/Z logical 的最小重量。
            self.D = np.min([dx,dz])                                                        # 码距取 X/Z 两类 logical 距离的较小值。

        self.name = f"{name_prefix}_n{self.N}_k{self.K}" if name is None else name          # 生成带 n、k 参数的量子码名称。

    def compute_ldpc_params(self):


        hx_l = np.max(np.sum(self.hx, axis=0))                                              # 构造 CSS 码的 hx_l 校验矩阵。
        hz_l = np.max(np.sum(self.hz, axis=0))                                              # 构造 CSS 码的 hz_l 校验矩阵。
        self.L = np.max([hx_l, hz_l]).astype(int)                                           # 保存 logical 矩阵 L，用于把错误预测投影到 observable。


        hx_q = np.max(np.sum(self.hx, axis=1))                                              # 构造 CSS 码的 hx_q 校验矩阵。
        hz_q = np.max(np.sum(self.hz, axis=1))                                              # 构造 CSS 码的 hz_q 校验矩阵。
        self.Q = np.max([hx_q, hz_q]).astype(int)                                           # 定位当前移位关系对应的数据或辅助量子比特。

    def compute_logicals(self):

        def compute_lz(ker_hx, im_hzT):



            log_stack = np.vstack([im_hzT, ker_hx])
            pivots = row_echelon(log_stack.T)[3]                                            # 用行阶梯化找 logical 组合中的主元。
            log_op_indices = [i for i in range(im_hzT.shape[0], log_stack.shape[0]) if i in pivots]
            log_ops = log_stack[log_op_indices]
            return log_ops

        self.lx = compute_lz(self.hz_perp, self.hx_basis)                                   # 由对偶空间和稳定子基生成 logical 算符。
        self.lz = compute_lz(self.hx_perp, self.hz_basis)                                   # 由对偶空间和稳定子基生成 logical 算符。

        return self.lx, self.lz

    def canonical_logicals(self):

        temp = inverse(self.lx @ self.lz.T % 2)                                             # 暂存当前行的循环块。
        self.lx = temp @ self.lx % 2                                                        # 按主元变换重新整理 logical X 基。

def create_circulant_matrix(l, pows):

    h = np.zeros((l,l), dtype=int)                                                          # 保存 detector-error 校验矩阵 H。
    for i in range(l):
        for c in pows:
            h[(i+c)%l, i] = 1                                                               # 保存 detector-error 校验矩阵 H。
    return h


def create_generalized_bicycle_codes(l, a, b, name=None):

    A = create_circulant_matrix(l, a)                                                       # 把循环块拼成一侧校验矩阵主体。
    B = create_circulant_matrix(l, b)                                                       # 把循环块拼成一侧校验矩阵主体。
    hx = np.hstack((A, B))                                                                  # 构造 CSS 码的 X/Z 校验矩阵。
    hz = np.hstack((B.T, A.T))                                                              # 构造 CSS 码的 X/Z 校验矩阵。
    return css_code(hx, hz, name=name, name_prefix="GB")                                    # 返回构造好的 CSS 量子码对象。


def hypergraph_product(h1, h2, name=None):

    m1, n1 = np.shape(h1)
    r1 = rank(h1)                                                                           # 计算两个经典校验矩阵的秩。
    k1 = n1 - r1                                                                            # 计算经典码及其转置码的自由度。
    k1t = m1 - r1                                                                           # 计算经典码及其转置码的自由度。

    m2, n2 = np.shape(h2)
    r2 = rank(h2)                                                                           # 计算两个经典校验矩阵的秩。
    k2 = n2 - r2                                                                            # 计算经典码及其转置码的自由度。
    k2t = m2 - r2                                                                           # 计算经典码及其转置码的自由度。


    N = n1 * n2 + m1 * m2                                                                   # 计算 hypergraph product 码的物理比特数或逻辑比特数。
    K = k1 * k2 + k1t * k2t                                                                 # 计算 hypergraph product 码的物理比特数或逻辑比特数。


    h1 = csr_matrix(h1)                                                                     # 把经典校验矩阵转为稀疏格式以构造 HGP 码。
    hx1 = kron(h1, identity(n2, dtype=int))                                                 # 构造 CSS 码的 hx1 校验矩阵。
    hx2 = kron(identity(m1, dtype=int), h2.T)                                               # 构造 CSS 码的 hx2 校验矩阵。
    hx = hstack([hx1, hx2]).toarray()                                                       # 构造 CSS 码的 X/Z 校验矩阵。

    h2 = csr_matrix(h2)                                                                     # 把经典校验矩阵转为稀疏格式以构造 HGP 码。
    hz1 = kron(identity(n1, dtype=int), h2)                                                 # 构造 CSS 码的 hz1 校验矩阵。
    hz2 = kron(h1.T, identity(m2, dtype=int))                                               # 构造 CSS 码的 hz2 校验矩阵。
    hz = hstack([hz1, hz2]).toarray()                                                       # 构造 CSS 码的 X/Z 校验矩阵。
    return css_code(hx, hz, name=name, name_prefix="HP")                                    # 返回构造好的 CSS 量子码对象。

def hamming_code(rank):

    rank = int(rank)                                                                        # 把矩阵秩转成普通整数用于维数计算。
    num_rows = (2**rank) - 1
    pcm = np.zeros((num_rows, rank), dtype=int)                                             # pcm 是当前构码步骤使用的 0/1 矩阵。
    for i in range(0, num_rows):
        pcm[i] = int2bin(i+1, rank)                                                         # pcm 是当前构码步骤使用的 0/1 矩阵。
    return pcm.T

def rep_code(d):

    pcm = np.zeros((d-1, d), dtype=int)                                                     # pcm 是当前构码步骤使用的 0/1 矩阵。
    for i in range(d-1):
        pcm[i, i] = 1                                                                       # pcm 是当前构码步骤使用的 0/1 矩阵。
        pcm[i, i+1] = 1                                                                     # pcm 是当前构码步骤使用的 0/1 矩阵。
    return pcm

def create_surface_codes(n):

    h = rep_code(n)                                                                         # 保存 detector-error 校验矩阵 H。
    return hypergraph_product(h, h, f"Surface_n{n**2 + (n-1)**2}_k{1}_d{n}")

def set_pcm_row(n, pcm, row_idx, i, j):

    i1, j1 = (i+1) % n, (j+1) % n
    pcm[row_idx][i*n+j] = pcm[row_idx][i1*n+j1] = 1
    pcm[row_idx][i1*n+j] = pcm[row_idx][i*n+j1] = 1

def create_rotated_surface_codes(n, name=None):

    assert n % 2 == 1, "n should be odd"
    n2 = n*n                                                                                # 计算棋盘型构造的格点规模。
    m = (n2-1) // 2                                                                         # 计算棋盘型构造的格点规模。
    hx = np.zeros((m, n2), dtype=int)                                                       # 构造 CSS 码的 X/Z 校验矩阵。
    hz = np.zeros((m, n2), dtype=int)                                                       # 构造 CSS 码的 X/Z 校验矩阵。
    x_idx = 0                                                                               # 维护棋盘型构造中 X/Z 校验行编号。
    z_idx = 0                                                                               # 维护棋盘型构造中 X/Z 校验行编号。

    for i in range(n-1):
        for j in range(n-1):
            if (i+j) % 2 == 0:
                set_pcm_row(n, hz, z_idx, i, j)
                z_idx += 1                                                                  # 维护棋盘型构造中 X/Z 校验行编号。
            else:
                set_pcm_row(n, hx, x_idx, i, j)
                x_idx += 1                                                                  # 维护棋盘型构造中 X/Z 校验行编号。


    for j in range(n-1):
        if j % 2 == 0:
            hx[x_idx][j] = hx[x_idx][j+1] = 1
        else:
            hx[x_idx][(n-1)*n+j] = hx[x_idx][(n-1)*n+(j+1)] = 1
        x_idx += 1                                                                          # 维护棋盘型构造中 X/Z 校验行编号。


    for i in range(n-1):
        if i % 2 == 0:
            hz[z_idx][i*n+(n-1)] = hz[z_idx][(i+1)*n+(n-1)] = 1
        else:
            hz[z_idx][i*n] = hz[z_idx][(i+1)*n] = 1
        z_idx += 1                                                                          # 维护棋盘型构造中 X/Z 校验行编号。

    return css_code(hx, hz, name=name, name_prefix="Rotated_Surface")                       # 返回构造好的 CSS 量子码对象。

def create_checkerboard_toric_codes(n, name=None):

    assert n % 2 == 0, "n should be even"
    n2 = n*n                                                                                # 计算棋盘型构造的格点规模。
    m = (n2) // 2                                                                           # 计算棋盘型构造的格点规模。
    hx = np.zeros((m, n2), dtype=int)                                                       # 构造 CSS 码的 X/Z 校验矩阵。
    hz = np.zeros((m, n2), dtype=int)                                                       # 构造 CSS 码的 X/Z 校验矩阵。
    x_idx = 0                                                                               # 维护棋盘型构造中 X/Z 校验行编号。
    z_idx = 0                                                                               # 维护棋盘型构造中 X/Z 校验行编号。

    for i in range(n):
        for j in range(n):
            if (i+j) % 2 == 0:
                set_pcm_row(n, hz, z_idx, i, j)
                z_idx += 1                                                                  # 维护棋盘型构造中 X/Z 校验行编号。
            else:
                set_pcm_row(n, hx, x_idx, i, j)
                x_idx += 1                                                                  # 维护棋盘型构造中 X/Z 校验行编号。

    return css_code(hx, hz, name=name, name_prefix="Toric")                                 # 返回构造好的 CSS 量子码对象。

def create_QC_GHP_codes(l, a, b, name=None):

    m, n = a.shape
    block_list = []                                                                         # 收集循环块，稍后拼成校验矩阵。
    for row in a:
        temp = []                                                                           # 暂存当前行的循环块。
        for s in row:
            if s >= 0:
                temp.append(create_circulant_matrix(l, [s]))
            else:
                temp.append(np.zeros((l,l), dtype=int))
        block_list.append(temp)
    A = np.block(block_list)                                                                # 把循环块拼成一侧校验矩阵主体。

    temp_b = create_circulant_matrix(l, b)                                                  # 构造循环移位矩阵块，用于 lifted product/BBCode。
    B = np.kron(np.identity(m, dtype=int), temp_b)                                          # 把循环块拼成一侧校验矩阵主体。
    hx = np.hstack((A, B))                                                                  # 构造 CSS 码的 X/Z 校验矩阵。
    B_T = np.kron(np.identity(n, dtype=int), temp_b.T)                                      # 构造循环移位矩阵块，用于 lifted product/BBCode。
    hz = np.hstack((B_T, A.T))                                                              # 构造 CSS 码的 X/Z 校验矩阵。
    return css_code(hx, hz, name=name, name_prefix=f"GHP")                                  # 返回构造好的 CSS 量子码对象。

def create_cyclic_permuting_matrix(n, shifts):

    A = np.full((n,n), -1, dtype=int)                                                       # 把循环块拼成一侧校验矩阵主体。
    for i, s in enumerate(shifts):
        for j in range(n):
            A[j, (j-i)%n] = s                                                               # 保存 A，用于拼接量子码校验矩阵块。
    return A

def create_bivariate_bicycle_codes(l, m, A_x_pows, A_y_pows, B_x_pows, B_y_pows, name=None):  # 构造双变量自行车码。



    S_l=create_circulant_matrix(l, [-1])                                                    # 构造循环移位矩阵块，用于 lifted product/BBCode。
    S_m=create_circulant_matrix(m, [-1])                                                    # 构造循环移位矩阵块，用于 lifted product/BBCode。
    x = kron(S_l, identity(m, dtype=int))                                                   # 构造循环移位矩阵块，用于 lifted product/BBCode。
    y = kron(identity(l, dtype=int), S_m)                                                   # 构造循环移位矩阵块，用于 lifted product/BBCode。
    A_list = [x**p for p in A_x_pows] + [y**p for p in A_y_pows]                            # 构造循环移位矩阵块，用于 lifted product/BBCode。
    B_list = [y**p for p in B_y_pows] + [x**p for p in B_x_pows]                            # 构造循环移位矩阵块，用于 lifted product/BBCode。
    A = reduce(lambda x,y: x+y, A_list).toarray()                                           # 把循环块拼成一侧校验矩阵主体。
    B = reduce(lambda x,y: x+y, B_list).toarray()                                           # 把循环块拼成一侧校验矩阵主体。
    hx = np.hstack((A, B))                                                                  # 构造 CSS 码的 X/Z 校验矩阵。
    hz = np.hstack((B.T, A.T))                                                              # 构造 CSS 码的 X/Z 校验矩阵。
    return css_code(hx, hz, name=name, name_prefix="BB", check_css=True), A_list, B_list    # 返回构造好的 CSS 量子码对象。


def readAlist(directory):
    alist_raw = []                                                                          # 解析 alist 文件中的度数和邻接表。
    with open(directory, "r") as f:
        lines = f.readlines()                                                               # 收集有限几何中的 incidence 行。
        for line in lines:

            line = line.rstrip().split(" ")                                                 # 解析 alist 文件中的度数和邻接表。

            line = list(map(int, line))
            alist_raw.append(line)
    alist_numpy = alistToNumpy(alist_raw)
    alist_numpy = alist_numpy.astype(int)
    return alist_numpy


def alistToNumpy(lines):

    nCols, nRows = lines[0]
    if len(lines[2]) == nCols and len(lines[3]) == nRows:
        startIndex = 4                                                                      # 解析 alist 文件中的度数和邻接表。
    else:
        startIndex = 2                                                                      # 解析 alist 文件中的度数和邻接表。
    matrix = np.zeros((nRows, nCols), dtype=float)                                          # matrix 是当前构码步骤使用的 0/1 矩阵。
    for col, nonzeros in enumerate(lines[startIndex:startIndex + nCols]):
        for rowIndex in nonzeros:
            if rowIndex != 0:
                matrix[rowIndex - 1, col] = 1                                               # matrix 是当前构码步骤使用的 0/1 矩阵。
    return matrix


def multiply_elements(a_b, c_d, n, m, k):

    a, b = a_b
    c, d = c_d
    return ((a + c * pow(k, b, n)) % n, (b+d) % m)

def idx2tuple(idx, m):

    b = idx % m                                                                             # 保存 b，用于拼接量子码校验矩阵块。
    a = (idx - b) / m                                                                       # 保存 a，用于拼接量子码校验矩阵块。
    return (a, b)

def create_2BGA(n, m, k, a_poly, b_poly, sr=False):


    l = n*m                                                                                 # 保存 error-logical 映射矩阵 L。
    A = np.zeros((l,l))                                                                     # 把循环块拼成一侧校验矩阵主体。
    for (a,b) in a_poly:
        if sr:
            x = b * pow(k, a, n) % n                                                        # 计算有限几何置换中的点编号。
            b = a                                                                           # 保存 b，用于拼接量子码校验矩阵块。
            a = x                                                                           # 保存 a，用于拼接量子码校验矩阵块。
        for i in range(l):
            c, d = idx2tuple(i, m)
            a_, b_ = multiply_elements((a,b), (c,d), n, m, k)
            idx = a_ * m + b_                                                               # 保存 idx，用于有限几何 incidence 矩阵构造。
            A[int(idx), i] += 1                                                             # 保存 A，用于拼接量子码校验矩阵块。

    A = A % 2                                                                               # 把循环块拼成一侧校验矩阵主体。

    B = np.zeros((l,l))                                                                     # 把循环块拼成一侧校验矩阵主体。
    for (a,b) in b_poly:
        if sr:
            x = b * pow(k, a, n) % n                                                        # 计算有限几何置换中的点编号。
            b = a                                                                           # 保存 b，用于拼接量子码校验矩阵块。
            a = x                                                                           # 保存 a，用于拼接量子码校验矩阵块。
        for i in range(l):
            c, d = idx2tuple(i, m)
            a_, b_ = multiply_elements((c,d), (a,b), n, m, k)
            idx = a_ * m + b_                                                               # 保存 idx，用于有限几何 incidence 矩阵构造。
            B[int(idx), i] += 1                                                             # 保存 B，用于拼接量子码校验矩阵块。

    B = B % 2                                                                               # 把循环块拼成一侧校验矩阵主体。
    hx = np.hstack((A, B))                                                                  # 构造 CSS 码的 X/Z 校验矩阵。
    hz = np.hstack((B.T, A.T))                                                              # 构造 CSS 码的 X/Z 校验矩阵。
    return css_code(hx, hz, name_prefix="2BGA", check_css=True)                             # 返回构造好的 CSS 量子码对象。


def find_girth(pcm):

    m, n = pcm.shape
    a1 = np.hstack((np.zeros((m,m)), pcm))                                                  # 把校验矩阵扩展成 Tanner 图邻接矩阵块。
    a2 = np.hstack((pcm.T, np.zeros((n,n))))                                                # 把校验矩阵扩展成 Tanner 图邻接矩阵块。
    adj_matrix = np.vstack((a1,a2))                                                         # adj_matrix 是当前构码步骤使用的 0/1 矩阵。
    n = len(adj_matrix)                                                                     # 读取 Tanner 图节点数。
    girth = float('inf')                                                                    # 保存 girth，表示 Tanner 图中当前找到的最短环长度。

    def bfs(start):

        nonlocal girth
        distance = [-1] * n                                                                 # BFS 距离数组，用于搜索 Tanner 图最短环。
        distance[start] = 0                                                                 # BFS 距离数组，用于搜索 Tanner 图最短环。
        queue = deque([start])                                                              # BFS 队列推进 Tanner 图最短环搜索。

        while queue:
            vertex = queue.popleft()                                                        # BFS 队列推进 Tanner 图最短环搜索。
            for neighbor, is_edge in enumerate(adj_matrix[vertex]):
                if is_edge:
                    if distance[neighbor] == -1:                                            # BFS 首次到达该节点时记录距离。

                        distance[neighbor] = distance[vertex] + 1                           # BFS 距离数组，用于搜索 Tanner 图最短环。
                        queue.append(neighbor)
                    elif distance[neighbor] >= distance[vertex] + 1:                        # 发现回边时用两端距离更新最短环长度。

                        girth = min(girth, distance[vertex] + distance[neighbor] + 1)       # 保存 girth，表示 Tanner 图中当前找到的最短环长度。


    for i in range(n):
        bfs(i)

    return girth if girth != float('inf') else -1

def gcd(f_coeff, g_coeff):

    return poly2coeff(gcd_inner(coeff2poly(f_coeff), coeff2poly(g_coeff)))

def gcd_inner(f, g, p=2):

    if len(f) < len(g):
        return gcd_inner(g,f,p)

    r = [0] * len(f)                                                                        # 保存 r，用于 GF(p) 多项式除法。
    r_mult = reciprocal(g[0], p)*f[0]                                                       # 计算多项式约减时首项消去倍数。

    for i in range(len(f)):
        if i < len(g):
            r[i] = f[i] - g[i] * r_mult                                                     # 保存 r，用于 GF(p) 多项式除法。
        else:
            r[i] = f[i]                                                                     # 保存 r，用于 GF(p) 多项式除法。
        if p != 0:
            r[i] %= p

    while abs(r[0]) < 0.0001:
        r.pop(0)
        if (len(r) == 0):
            return g

    return gcd_inner(r, g, p)


def reciprocal(n, p=0):
    if p == 0:
        return 1/n
    for i in range(p):
        if (n*i) % p == 1:
            return i
    return None

def coeff2poly(coeff):

    lead = max(coeff)                                                                       # 把指数集合转换成多项式 0/1 系数向量。
    poly = np.zeros(lead+1, dtype=int)                                                      # 把指数集合转换成多项式 0/1 系数向量。
    for i in coeff:
        poly[lead-i] = 1                                                                    # 把指数集合转换成多项式 0/1 系数向量。
    return list(poly)

def poly2coeff(poly):

    l = len(poly) - 1                                                                       # 保存 error-logical 映射矩阵 L。
    return [l-i for i in range(l+1) if poly[i]][::-1]


def create_cycle_assemble_codes(p, sigma):


    first_row = [pow(sigma, i, p) for i in range(p-1)]                                      # 构造循环矩阵的首行。
    mat = np.zeros((p-1, p-1), dtype=int)                                                   # mat 是当前构码步骤使用的 0/1 矩阵。
    mat[0, :] = first_row                                                                   # mat 是当前构码步骤使用的 0/1 矩阵。
    for i in range(1, p-1):
        mat[i, :] = np.roll(mat[i-1, :], 1)                                                 # mat 是当前构码步骤使用的 0/1 矩阵。
    mat = np.hstack((np.ones((p-1,1)), mat)).astype(int)                                    # mat 是当前构码步骤使用的 0/1 矩阵。
    first_half = (p-1)//2                                                                   # 取循环结构的一半作为 CAMEL 构造块数。
    block_list = []                                                                         # 收集循环块，稍后拼成校验矩阵。
    for row in mat[:first_half]:
        temp = []                                                                           # 暂存当前行的循环块。
        for s in row:
            temp.append(create_circulant_matrix(p, [-s]))
        block_list.append(temp)
    A = np.block(block_list)                                                                # 把循环块拼成一侧校验矩阵主体。
    hx = np.hstack((A, np.ones((first_half*p,1))))                                          # 构造 CSS 码的 X/Z 校验矩阵。
    block_list = []                                                                         # 收集循环块，稍后拼成校验矩阵。
    for row in mat[first_half:]:
        temp = []                                                                           # 暂存当前行的循环块。
        for s in row:
            temp.append(create_circulant_matrix(p, [-s]))
        block_list.append(temp)
    B = np.block(block_list)                                                                # 把循环块拼成一侧校验矩阵主体。
    hz = np.hstack((B, np.ones((first_half*p,1))))                                          # 构造 CSS 码的 X/Z 校验矩阵。
    return css_code(hx, hz, name_prefix=f"CAMEL", check_css=True)                           # 返回构造好的 CSS 量子码对象。

def strip_leading_zeros(poly):

    if not poly:
        return poly
    i = len(poly) - 1                                                                       # 从最高次项开始寻找多项式有效长度。
    while i >= 0 and poly[i] == 0:                                                          # 从多项式高次项开始跳过前导零。
        i -= 1                                                                              # 继续向低次项寻找第一个非零系数。
    return poly[:i+1]

def poly_divmod(a, b, p):

    a = strip_leading_zeros(a)                                                              # 去掉被除多项式的前导零。
    b = strip_leading_zeros(b)                                                              # 去掉除式多项式的前导零。

    deg_a = len(a) - 1                                                                      # 记录被除多项式次数。
    deg_b = len(b) - 1                                                                      # 记录除式多项式次数。
    if deg_a < deg_b:
        return [0], a

    inv_lead_b = pow(int(b[-1]), p-2, p)                                                    # 计算除式最高次系数在 GF(p) 中的逆元。

    q = [0] * (deg_a - deg_b + 1)                                                           # 初始化多项式除法的商。
    r = a[:]                                                                                # 初始化多项式除法的余数。

    while len(r) - 1 >= deg_b and any(r):                                                   # 当余数次数仍不低于除式时继续约减。
        deg_r = len(r) - 1                                                                  # 记录当前余数多项式次数。
        lead_r = r[-1]                                                                      # 读取当前余数最高次系数。
        factor = (lead_r * inv_lead_b) % p                                                  # 计算本轮要消去最高次项的倍数。
        shift = deg_r - deg_b                                                               # 确定本轮商项对应的次数偏移。
        q[shift] = factor                                                                   # 写入本轮多项式除法得到的商系数。
        for i in range(deg_b + 1):
            r[shift + i] = (r[shift + i] - factor * b[i]) % p                               # 用除式的平移倍数约减余数。

        r = strip_leading_zeros(r)                                                          # 整理余数多项式的前导零。


    q = strip_leading_zeros(q)                                                              # 整理商多项式的前导零。
    r = strip_leading_zeros(r)                                                              # 整理余数多项式的前导零。
    if not q:
        q = [0]                                                                             # 初始化多项式除法的商。
    if not r:
        r = [0]                                                                             # 保存 r，用于 GF(p) 多项式除法。

    return q, r

def multiply_polynomials(a, b, m, primitive_polynomial):

    result = 0                                                                              # 初始化 GF(2^m) 乘法累积结果。
    while b:
        if b & 1:
            result ^= a                                                                     # 当乘数当前位为 1 时累加被乘数。
        b >>= 1                                                                             # 移到乘数的下一位。
        a <<= 1                                                                             # 被乘数乘以 x，准备下一位运算。
        if a & (1 << m):
            a ^= primitive_polynomial                                                       # 超过域大小时用本原多项式约减。
    return result

def generate_log_antilog_tables(m, primitive_polynomial):

    gf_size = 2**m                                                                          # 计算 GF(2^m) 的元素个数。
    log_table = [-1] * gf_size                                                              # 初始化有限域乘法用的对数表。
    antilog_table = [0] * gf_size                                                           # 初始化有限域乘法用的对数表。


    alpha = 1                                                                               # 从有限域乘法生成元 alpha 开始枚举元素。
    for i in range(gf_size - 1):
        antilog_table[i] = alpha                                                            # 记录 alpha 的幂对应的有限域元素。
        log_table[alpha] = i                                                                # 记录有限域元素对应的 alpha 幂指数。


        alpha = multiply_polynomials(alpha, 2, m, primitive_polynomial)                     # 从有限域乘法生成元 alpha 开始枚举元素。


    log_table[0] = -1                                                                       # 把 0 单独标记为没有对数。

    return log_table, antilog_table


def construct_vector(m, log_table, antilog_table):

    gf_size = 2**m                                                                          # 计算 GF(2^m) 的元素个数。
    vector = [-1] * gf_size                                                                 # 初始化有限几何构造所需的查表向量。

    for i in range(1, gf_size):


        sum_val = 1 ^ antilog_table[i % (gf_size - 1)]                                      # 计算有限域中 1 与当前元素相加的结果。

        if sum_val < gf_size and log_table[sum_val] != -1:                                  # 只有能在对数表中找到的有限域元素才写入映射。
            vector[i] = log_table[sum_val]                                                  # 记录有限几何构造中的指数映射。

    return vector

def get_primitive_polynomial(m):





    if m == 2:                                                                              # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b111                                                        # 为当前扩域次数选择本原多项式。
    elif m == 3:                                                                            # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b1011                                                       # 为当前扩域次数选择本原多项式。
    elif m == 4:                                                                            # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b10011                                                      # 为当前扩域次数选择本原多项式。
    elif m == 6:                                                                            # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b1011011                                                    # 为当前扩域次数选择本原多项式。
    elif m == 8:                                                                            # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b100011101                                                  # 为当前扩域次数选择本原多项式。
    elif m == 9:                                                                            # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b1000010001                                                 # 为当前扩域次数选择本原多项式。
    elif m == 10:                                                                           # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b10001101111                                                # 为当前扩域次数选择本原多项式。
    elif m == 12:                                                                           # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b1000011101011                                              # 为当前扩域次数选择本原多项式。
    elif m == 15:                                                                           # 按扩域次数选择预置的本原多项式。
        primitive_polynomial = 0b1000000000110101                                           # 为当前扩域次数选择本原多项式。
    else:
        raise ValueError(f"Unsupported m={m}, use the galois package to find the Conway polynomial yourself.") # 未内置该扩域次数的本原多项式时提示调用者。
    return primitive_polynomial

def create_EG_codes(s):


    order = 2 ** (2*s) - 1                                                                  # 计算有限几何循环群阶。
    extension = 2*s                                                                         # 确定扩域次数，用来生成 GF 表。
    primitive_polynomial = get_primitive_polynomial(extension)                              # 为当前扩域次数选择本原多项式。
    log_table, antilog_table = generate_log_antilog_tables(extension, primitive_polynomial) # 初始化有限域乘法用的对数表。
    vector = construct_vector(extension, log_table, antilog_table)                          # 初始化有限几何构造所需的查表向量。


    log_beta = 2 ** s + 1                                                                   # 计算几何构造中的 beta 指数。

    lines = []                                                                              # 收集有限几何中的 incidence 行。
    for i in range(order):
        for j in range(log_beta):
            incidence_vec = np.zeros(2 ** (2*s))                                            # 初始化一条有限几何直线对应的 incidence 向量。

            incidence_vec[i+1] = 1                                                          # 把当前点加入 incidence 向量。

            for k in range(2 ** s):
                idx = (k * log_beta + j - i) % order                                        # 计算当前点在有限几何循环表示中的指数位置。
                if idx == 0:                                                                # 指数为 0 时对应无穷远点位置。
                    incidence_vec[0] = 1                                                    # 把无穷远点加入 incidence 向量。
                else:
                    c = (i + vector[idx]) % order                                           # 把指数映射回 incidence 向量中的点编号。
                    incidence_vec[c+1] = 1                                                  # 把映射得到的点加入 incidence 向量。
            lines.append(incidence_vec)

    H = np.unique(np.array(lines).astype(bool), axis=0).T                                   # 保存 detector-error 校验矩阵 H。
    num_row, num_col = H.shape                                                              # 读取有限几何校验矩阵尺寸。
    assert num_col == 2 ** (2*s) + 2 ** s
    hx = np.hstack((H, np.ones((num_row,1))))                                               # 构造 CSS 码的 X/Z 校验矩阵。
    hz = np.hstack((H, np.ones((num_row,1))))                                               # 构造 CSS 码的 X/Z 校验矩阵。
    return  css_code(hx, hz, name_prefix=f"EG", check_css=True)                             # 返回构造好的 CSS 量子码对象。
