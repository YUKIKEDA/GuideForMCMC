# 4.1 ギブスサンプリングにおける条件付きサンプリング

本節では、**ギブスサンプリング**（Gibbs sampling）の基本を学びます。MH 法が「提案 → 受理/リジェクト」で推移を決めるのに対し、ギブスサンプリングは各パラメータの**条件付き分布**から直接サンプリングすることで推移を構成します。full conditional の概念、システマティック／ランダムスキャン、そして MH 法との関係を扱います。

---

## 4.1.1 full conditional の概念

### 定義

パラメータを $\boldsymbol{\theta} = (\theta_1, \theta_2, \ldots, \theta_d)^\top$ とし、目標分布を $\pi(\boldsymbol{\theta})$（事後分布 $p(\boldsymbol{\theta} \mid \mathbf{y})$ に相当）とします。

$\theta_j$ の **full conditional**（完全条件付き分布）とは、
$$p(\theta_j \mid \boldsymbol{\theta}_{-j}) = p(\theta_j \mid \theta_1, \ldots, \theta_{j-1}, \theta_{j+1}, \ldots, \theta_d)$$
で、**その他の全パラメータ $\boldsymbol{\theta}_{-j}$ を固定したときの $\theta_j$ の条件付き分布**のことです。

記号 $\boldsymbol{\theta}_{-j} = (\theta_1, \ldots, \theta_{j-1}, \theta_{j+1}, \ldots, \theta_d)$ は「$j$ 番目を除いた」ベクトルを表します。

### ベイズの定理との関係

事後分布 $p(\boldsymbol{\theta} \mid \mathbf{y}) \propto p(\mathbf{y} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta})$ のとき、
$$p(\theta_j \mid \boldsymbol{\theta}_{-j}, \mathbf{y}) \propto p(\mathbf{y} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta})$$

$\boldsymbol{\theta}_{-j}$ を定数とみなすと、右辺は $\theta_j$ だけの関数になります。$\theta_j$ についての比例定数（正規化定数）を除いた形が full conditional です。

### 具体例：正規–逆ガンマモデル

$y_i \sim \mathcal{N}(\mu, \sigma^2)$（$i = 1, \ldots, n$）、事前 $p(\mu, \sigma^2) \propto 1/\sigma^2$ のとき、

- **$\mu$ の full conditional**：$\boldsymbol{\theta}_{-\mu} = \sigma^2$ を固定。尤度は $\mu$ について正規型なので、
  $$p(\mu \mid \sigma^2, \mathbf{y}) = \mathcal{N}\left(\bar{y}, \frac{\sigma^2}{n}\right)$$

- **$\sigma^2$ の full conditional**：$\boldsymbol{\theta}_{-\sigma^2} = \mu$ を固定。尤度は $\sigma^2$ について逆ガンマ型、
  $$p(\sigma^2 \mid \mu, \mathbf{y}) = \text{Inverse-Gamma}\left(\frac{n}{2}, \frac{1}{2}\sum_i (y_i - \mu)^2\right)$$

このように、共役事前を用いると full conditional が標準的な分布になり、**直接サンプリング可能**になります。

### full conditional が役立つ理由

- 多変量の同時分布 $\pi(\boldsymbol{\theta})$ から直接サンプリングする代わりに、1 変量（または少数変量）の full conditional を繰り返し使う
- full conditional が解析的に求まり、かつサンプリング可能な分布なら、**受理・リジェクトなし**で更新できる
- 実装が単純で、多くの場合に効率的

---

## 4.1.2 システマティックスキャンとランダムスキャン

### システマティックスキャン（Systematic Scan）

**システマティックスキャン**では、パラメータを固定した順番で 1 つずつ更新します。

1. $\theta_1^{(t+1)} \sim p(\theta_1 \mid \theta_2^{(t)}, \ldots, \theta_d^{(t)})$
2. $\theta_2^{(t+1)} \sim p(\theta_2 \mid \theta_1^{(t+1)}, \theta_3^{(t)}, \ldots, \theta_d^{(t)})$
3. $\ldots$
4. $\theta_d^{(t+1)} \sim p(\theta_d \mid \theta_1^{(t+1)}, \ldots, \theta_{d-1}^{(t+1)})$

各更新で、**直前に更新した値**をすぐに使います。1 スキャンで $d$ 回のサンプリングを行い、1 つの「新しい」状態 $\boldsymbol{\theta}^{(t+1)}$ が得られます。

### ランダムスキャン（Random Scan）

**ランダムスキャン**では、各ステップで**ランダムに 1 成分** $j$ を選び、その full conditional だけを更新します。

1. $j \sim \text{Uniform}\{1, 2, \ldots, d\}$（または重み付きで選択）
2. $\theta_j^{(t+1)} \sim p(\theta_j \mid \boldsymbol{\theta}_{-j}^{(t)})$
3. $\theta_i^{(t+1)} = \theta_i^{(t)}$（$i \neq j$）

1 ステップで 1 成分しか更新しないため、同じ「1 スキャン」あたりの計算量で比較すると、システマティックより更新回数が少なくなります。

### 比較

| 観点             | システマティック             | ランダム                               |
| ---------------- | ---------------------------- | -------------------------------------- |
| 更新順序         | 固定（1, 2, …, d）           | ランダム                               |
| 1 スキャンあたり | 全成分を 1 回ずつ更新        | 1 成分だけ更新                         |
| 理論的な収束     | 定常分布への収束が保証される | 同様に保証される（適切な選び方で）     |
| 実装             | 単純、予測可能               | やや複雑、順序の偏りの影響に注意       |
| 効率             | 成分の相関・順序に依存       | ランダム性により偏りを減らす場合もある |

多くの実務では**システマティックスキャン**が使われます。ランダムスキャンは、成分ごとに更新コストが異なる場合や、理論的な解析の便宜で使われることがあります。

---

## 4.1.3 ギブスサンプリングはメトロポリスの特殊ケース

### 主張

各成分の full conditional からサンプリングするギブス更新は、**受理確率 1 のメトロポリス・ヘイスティングス更新**として解釈できます。つまり、ギブスサンプリングは MH 法の特別な場合です。

### 導出の考え方

成分 $j$ を更新するステップを考えます。

- **提案**：$q(\theta_j^* \mid \boldsymbol{\theta}) = p(\theta_j^* \mid \boldsymbol{\theta}_{-j})$（full conditional を提案分布として使う）
- **受理確率**：MH の受理確率は
  $$\alpha = \min\left(1, \frac{\pi(\theta_j^*, \boldsymbol{\theta}_{-j}) \, q(\theta_j \mid \theta_j^*, \boldsymbol{\theta}_{-j})}{\pi(\theta_j, \boldsymbol{\theta}_{-j}) \, q(\theta_j^* \mid \boldsymbol{\theta})}\right)$$

ここで $q(\theta_j^* \mid \boldsymbol{\theta}) = p(\theta_j^* \mid \boldsymbol{\theta}_{-j})$、$q(\theta_j \mid \theta_j^*, \boldsymbol{\theta}_{-j}) = p(\theta_j \mid \boldsymbol{\theta}_{-j})$ です。

目標分布 $\pi(\boldsymbol{\theta}) = p(\boldsymbol{\theta} \mid \mathbf{y})$ について
$$p(\theta_j \mid \boldsymbol{\theta}_{-j}) = \frac{\pi(\theta_j, \boldsymbol{\theta}_{-j})}{\int \pi(\theta_j', \boldsymbol{\theta}_{-j}) \, d\theta_j'}$$
なので、
$$\frac{\pi(\theta_j^*, \boldsymbol{\theta}_{-j})}{\pi(\theta_j, \boldsymbol{\theta}_{-j})} = \frac{p(\theta_j^* \mid \boldsymbol{\theta}_{-j})}{p(\theta_j \mid \boldsymbol{\theta}_{-j})}$$

したがって
$$\frac{\pi(\theta_j^*, \boldsymbol{\theta}_{-j}) \, p(\theta_j \mid \boldsymbol{\theta}_{-j})}{\pi(\theta_j, \boldsymbol{\theta}_{-j}) \, p(\theta_j^* \mid \boldsymbol{\theta}_{-j})} = 1$$
となり、**受理確率は常に 1** です。

### 含意

- ギブス更新は受理・リジェクトが不要
- full conditional が標準分布のとき、効率的にサンプリングできる
- MH の枠組みで、提案を full conditional にした場合の特別ケースとして理解できる
- full conditional から直接サンプリングできない場合は、その成分だけ **MH ステップ**（メトロポリス内ギブス、4.2.3）に置き換える拡張が自然

### なぜ受理率 1 か

提案分布を full conditional にすると、「現在の状態のもとでの条件付き分布」から候補を生成しているので、すでに目標分布の構造に沿っています。そのため、受理確率が 1 で済みます。

---

## まとめ：4.1 のポイント

| 概念                         | 要点                                                                                          |
| ---------------------------- | --------------------------------------------------------------------------------------------- |
| **full conditional**         | $p(\theta_j \mid \boldsymbol{\theta}_{-j})$。他成分を固定したときの $\theta_j$ の条件付き分布 |
| **システマティックスキャン** | 1, 2, …, d の順に 1 成分ずつ、直前に更新した値を使って更新                                    |
| **ランダムスキャン**         | 各ステップでランダムに 1 成分を選んで更新                                                     |
| **MH との関係**              | 提案を full conditional にすると受理率 1。ギブスは MH の特殊ケース                            |

4.2 節では、full conditional から直接サンプリングできる条件、ブロック化、そしてサンプリングが難しい場合の**メトロポリス内ギブス**を扱います。
