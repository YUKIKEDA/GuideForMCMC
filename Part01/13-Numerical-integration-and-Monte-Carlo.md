# 1.3 数値積分とモンテカルロ法

本節では、ベイズ推定における高次元積分を数値的に扱う手法を学びます。従来の数値積分の限界、単純モンテカルロ、重点サンプリングを経て、それらの限界を超えるために **MCMC が必要となる理由** を明確にします。

---

## 1.3.1 高次元積分の困難さ

### ベイズ推定における積分

1.2 で学んだように、ベイズ推定では次のような積分が登場します。

- **正規化定数**：$p(\mathbf{y}) = \int p(\mathbf{y} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta}) \, d\boldsymbol{\theta}$
- **事後期待値**：$E[h(\boldsymbol{\theta}) \mid \mathbf{y}] = \int h(\boldsymbol{\theta}) \, p(\boldsymbol{\theta} \mid \mathbf{y}) \, d\boldsymbol{\theta}$
- **予測分布**：$p(y_{\text{new}} \mid \mathbf{y}) = \int p(y_{\text{new}} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta} \mid \mathbf{y}) \, d\boldsymbol{\theta}$

いずれも $d$ 次元パラメータ $\boldsymbol{\theta} \in \mathbb{R}^d$ に関する多重積分です。

### 次元の呪い（Curse of Dimensionality）

**1 次元**の区間 $[a, b]$ を $n$ 分割するとき、格子点の数は $n$ 個。

**$d$ 次元**では、各軸を $n$ 分割すると格子点は $n^d$ 個になります。

| 次元 $d$ | $n=10$ のときの点数 | $n=100$ のとき |
| -------- | ------------------- | -------------- |
| 1        | 10                  | 100            |
| 5        | $10^5$              | $10^{10}$      |
| 10       | $10^{10}$           | $10^{20}$      |
| 20       | $10^{20}$           | $10^{40}$      |

計算量が次元に対して指数的に増加し、高次元では実用的でなくなります。これが**次元の呪い**です。

### 従来の数値積分の限界

| 手法         | 特徴                           | 高次元での問題               |
| ------------ | ------------------------------ | ---------------------------- |
| 台形則       | 区間を等分割して近似           | 点数の指数増加               |
| シンプソン則 | 放物線で近似                   | 同様                         |
| ガウス求積   | 少ない点で高精度               | 次元が増えると点数が急増     |
| 適応的積分   | 被積分関数の形に合わせて細分割 | 高次元では適応が複雑で非効率 |

**結論**：高次元では、格子に基づく手法は現実的ではありません。代わりに、**確率的サンプリング**によるモンテカルロ法が有効です。

### モンテカルロの利点

モンテカルロ法では、積分を「期待値」として捉え、その期待値を**サンプル平均**で推定します。収束速度は次元に依存せず $O(1/\sqrt{n})$（1.1.6 の CLT）であり、次元の呪いを回避できます。

---

## 1.3.2 単純モンテカルロ積分

### 積分の期待値表現

目標の積分を
$$I = \int h(\boldsymbol{\theta}) \, p(\boldsymbol{\theta}) \, d\boldsymbol{\theta} = E_p[h(\boldsymbol{\theta})]$$

と書きます。$p$ は確率密度、$h$ は任意の関数です。

**例**：$h(\boldsymbol{\theta}) = \boldsymbol{\theta}$ なら $I$ は期待値。$h(\boldsymbol{\theta}) = \mathbb{1}_{A}(\boldsymbol{\theta})$ なら $I$ は $A$ の確率。

### 単純モンテカルロ推定量

$p$ から直接サンプリングできると仮定し、$\boldsymbol{\theta}^{(1)}, \ldots, \boldsymbol{\theta}^{(n)} \sim p$ を i.i.d. に生成するとき、

$$\hat{I}_n = \frac{1}{n} \sum_{i=1}^{n} h(\boldsymbol{\theta}^{(i)})$$

を**単純モンテカルロ**（Simple / Naive Monte Carlo）推定量といいます。

### 一致性と漸近正規性

大数の法則より $\hat{I}_n \xrightarrow{P} I$（一致性）。

中心極限定理より
$$\sqrt{n}(\hat{I}_n - I) \xrightarrow{d} \mathcal{N}(0, \sigma_h^2), \quad \sigma_h^2 = \text{Var}_p[h(\boldsymbol{\theta})]$$

標準誤差はおおよそ $\sigma_h / \sqrt{n}$。精度を 10 倍にするにはサンプル数を 100 倍にする必要があります。

### ベイズ推定への適用

事後分布 $p(\boldsymbol{\theta} \mid \mathbf{y})$ から i.i.d. サンプル $\boldsymbol{\theta}^{(1)}, \ldots, \boldsymbol{\theta}^{(n)}$ が得られれば、

$$E[h(\boldsymbol{\theta}) \mid \mathbf{y}] \approx \frac{1}{n} \sum_{i=1}^{n} h(\boldsymbol{\theta}^{(i)})$$

と推定できます。

**問題**：事後分布 $p(\boldsymbol{\theta} \mid \mathbf{y})$ は複雑で、**i.i.d. サンプルを直接生成できない**場合がほとんどです。正規化定数が不明であり、標準的な分布からのサンプリング手法をそのまま使えません。

この困難を乗り越える方法の一つが**重点サンプリング**です。さらに、重点サンプリングにも限界があり、**MCMC** が必要になります。

---

## 1.3.3 重点サンプリング（Importance Sampling）

### アイデア

目標分布 $p$ から直接サンプリングできないとき、**サンプリング可能な提案分布** $q$ からサンプルを取り、重みを付けて $p$ に関する期待値を推定します。

### 基本式

$q(\boldsymbol{\theta}) > 0$ なる $p(\boldsymbol{\theta}) > 0$ の点で、

$$E_p[h(\boldsymbol{\theta})] = \int h(\boldsymbol{\theta}) \, p(\boldsymbol{\theta}) \, d\boldsymbol{\theta} = \int h(\boldsymbol{\theta}) \, \frac{p(\boldsymbol{\theta})}{q(\boldsymbol{\theta})} \, q(\boldsymbol{\theta}) \, d\boldsymbol{\theta} = E_q\left[ h(\boldsymbol{\theta}) \, w(\boldsymbol{\theta}) \right]$$

ここで **importance weight**（重点重み）は
$$w(\boldsymbol{\theta}) = \frac{p(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$$

### 正規化されていない密度の場合

ベイズでは $p(\boldsymbol{\theta} \mid \mathbf{y}) \propto p(\mathbf{y} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta})$ であり、正規化定数 $Z = p(\mathbf{y})$ が不明です。  
$p^*(\boldsymbol{\theta}) = p(\mathbf{y} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta})$（非正規化事後）とし、$q$ から $\boldsymbol{\theta}^{(1)}, \ldots, \boldsymbol{\theta}^{(n)} \sim q$ をサンプリングします。

重みを $w_i = p^*(\boldsymbol{\theta}^{(i)}) / q(\boldsymbol{\theta}^{(i)})$ とすると、

$$E_p[h(\boldsymbol{\theta}) \mid \mathbf{y}] = \frac{\int h(\boldsymbol{\theta}) \, p^*(\boldsymbol{\theta}) \, d\boldsymbol{\theta}}{\int p^*(\boldsymbol{\theta}) \, d\boldsymbol{\theta}} \approx \frac{\sum_{i=1}^{n} w_i \, h(\boldsymbol{\theta}^{(i)})}{\sum_{i=1}^{n} w_i}$$

これを**正規化重点サンプリング**（normalized importance sampling）といいます。分母により正規化定数をキャンセルできるのが利点です。

### アルゴリズム（正規化重点サンプリング）

1. 提案分布 $q$ を選ぶ
2. $\boldsymbol{\theta}^{(1)}, \ldots, \boldsymbol{\theta}^{(n)} \sim q$ を生成
3. 各 $i$ について $w_i = p^*(\boldsymbol{\theta}^{(i)}) / q(\boldsymbol{\theta}^{(i)})$ を計算
4. $\hat{E}[h] = \frac{\sum_i w_i h(\boldsymbol{\theta}^{(i)})}{\sum_i w_i}$ を推定値とする

### 提案分布 $q$ の選択

重点サンプリングの効率は $q$ の選び方に大きく依存します。

**理想**：$q \propto |h| \cdot p$ のとき、分散が最小になる（最適提案分布）。

**実務的な指針**：
- $q$ の裾が $p$ より少なくとも同じくらい重いこと（裾が軽いと $w$ が発散しやすい）
- $p$ の質量が大きい領域を $q$ がカバーしていること
- 解析的にサンプリング・評価が容易な $q$（正規分布など）を選ぶことが多い

### 有効サンプルサイズ（Effective Sample Size, ESS）

重みが偏ると、実質的に有効なサンプル数は $n$ より少なくなります。

$$\text{ESS} \approx \frac{\left( \sum_{i=1}^{n} w_i \right)^2}{\sum_{i=1}^{n} w_i^2}$$

$w_i$ が一様に近いほど ESS は $n$ に近く、一部の $w_i$ だけが大きいと ESS は小さくなります。ESS が極端に小さい場合は、提案分布 $q$ の見直しが必要です。

### 重点サンプリングの長所

- 正規化定数が未知でも期待値推定が可能
- i.i.d. サンプルなので、収束の理論が扱いやすい
- 実装が比較的単純

---

## 1.3.4 重点サンプリングの限界とリジェクションサンプリング

### 重点サンプリングの限界

| 限界                  | 説明                                                                                |
| --------------------- | ----------------------------------------------------------------------------------- |
| **次元**              | $d$ が大きいと、$p$ と $q$ が合う領域が相対的に小さくなり、$w$ の分散が爆発しやすい |
| **提案分布の設計**    | 良い $q$ を決めるには $p$ の形状の知識が必要。複雑な事後では困難                    |
| **重みの degeneracy** | ごく少数のサンプルに重みが集中し、ESS が非常に小さくなる                            |
| **事後が複雑**        | 多峰・細長い形状・裾が重いなど、単純な $q$ では近似しづらい                         |

特に、**高次元で複雑な事後分布**に対しては、重点サンプリングだけでは効率が悪く、実用的でない場合が多くあります。

### リジェクションサンプリング（Rejection Sampling）

目標分布 $p$ の**サンプル**を直接生成する古典的な手法です。

**設定**：$p(\boldsymbol{\theta}) = \tilde{p}(\boldsymbol{\theta}) / Z$（$\tilde{p}$ は非正規化密度、$Z$ は未知）とし、提案分布 $q$ と定数 $M$ で
$$\tilde{p}(\boldsymbol{\theta}) \leq M \cdot q(\boldsymbol{\theta}) \quad (\forall \boldsymbol{\theta})$$
を満たすとする。

**アルゴリズム**：
1. $\boldsymbol{\theta}^* \sim q$ を生成
2. $u \sim \text{Uniform}(0, 1)$ を生成
3. $u \leq \tilde{p}(\boldsymbol{\theta}^*) / (M \cdot q(\boldsymbol{\theta}^*))$ なら $\boldsymbol{\theta}^*$ を採択、そうでなければリジェクトして 1 に戻る
4. 採択されるまで 1–3 を繰り返す

採択されたサンプルは $p$ からの i.i.d. サンプルとなります。

### リジェクションサンプリングの限界

| 限界             | 説明                                                                                                                  |
| ---------------- | --------------------------------------------------------------------------------------------------------------------- |
| **$M$ の存在**   | 全ての $\boldsymbol{\theta}$ で $\tilde{p} \leq M q$ となる $M$ が必要。裾が重いと $M$ が巨大になり受理率が極端に低下 |
| **受理率**       | 受理確率は $1/M$ 程度。高次元では $M$ が指数関数的に大きくなり、ほとんど受理されない                                  |
| **提案の難しさ** | $q$ が $p$ を「包む」必要があり、形状が複雑だと適切な $q$ の設計が困難                                                |

**結論**：リジェクションサンプリングも、高次元・複雑な事後分布には向いていません。

### なぜ MCMC が必要か

これまでの手法の限界をまとめると：

| 手法                       | 前提・要求                           | 高次元・複雑な事後での限界     |
| -------------------------- | ------------------------------------ | ------------------------------ |
| 単純モンテカルロ           | $p$ から直接 i.i.d. サンプリング可能 | 事後からは直接サンプリング困難 |
| 重点サンプリング           | $p$ に合う提案分布 $q$ の設計        | 重みの degeneracy、ESS の低下  |
| リジェクションサンプリング | 全体を包む $q$ と有界な $M$          | 受理率の急減                   |

**MCMC** は、これらの制約を緩和します。

- **正規化定数不要**：$p^* \propto p$ の形だけでよい
- **i.i.d. は不要**：マルコフ連鎖の定常分布として $p$ を実現
- **提案分布の負荷が小さい**：各ステップで局所的な提案でよく、全体を包む必要がない
- **高次元へスケール**：適切なアルゴリズム（HMC など）であれば、高次元でも効率よく探索可能

次の章（第 2 章 マルコフ連鎖の理論）では、このマルコフ連鎖に基づくサンプリングの数学的基礎を学びます。

---

## まとめ：1.3 と MCMC への架橋

| 概念                       | 要点                                                                      |
| -------------------------- | ------------------------------------------------------------------------- |
| 高次元積分の困難           | 格子ベースの数値積分は次元の呪いで破綻。モンテカルロが有効                |
| 単純モンテカルロ           | $p$ から i.i.d. サンプルが取れれば有効。事後からは通常取れない            |
| 重点サンプリング           | 提案分布 $q$ を用いて期待値を推定。正規化定数不要だが、高次元で重みが劣化 |
| リジェクションサンプリング | $p$ から直接サンプルを生成可能。高次元では受理率が著しく低下              |
| MCMC の必要性              | 正規化不要・局所提案で済む・高次元にも適用可能                            |

第 2 章では、マルコフ連鎖がどのように「事後分布からのサンプリング」を実現するかを学びます。
