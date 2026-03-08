# 1.1 確率論の基礎

本節では、MCMC（マルコフ連鎖モンテカルロ法）を理解するために必要な確率論の基礎を体系的に学びます。初学者向けの直感的説明から始め、上級者向けの形式的な定式化まで、段階的にカバーします。

---

## 1.1.1 確率空間と確率測度

### 直感的理解（初学者向け）

**確率**とは、「不確実な現象が起こる度合いを 0 から 1 の数で表したもの」です。

- **0**：絶対に起きない
- **1**：必ず起きる
- **0.5**：起こる確率と起こらない確率が同じ

例えば、コイン投げで表が出る確率は 0.5、サイコロで 6 が出る確率は 1/6 です。

### 確率の三公理（Kolmogorov, 1933）

より厳密には、確率は次の三つの公理を満たす関数として定義されます。

1. **非負性**：任意の事象 $A$ に対して $P(A) \geq 0$
2. **規格化**：全事象（標本空間全体）$\Omega$ に対して $P(\Omega) = 1$
3. **加法性**：排反な事象 $A$ と $B$（$A \cap B = \emptyset$）に対して  
   $P(A \cup B) = P(A) + P(B)$

 countable additivity（可算加法性）：排反な事象の列 $A_1, A_2, \ldots$ に対して
$$P\left(\bigcup_{i=1}^{\infty} A_i\right) = \sum_{i=1}^{\infty} P(A_i)$$

### 確率空間の形式的定義

**確率空間**は三つ組 $(\Omega, \mathcal{F}, P)$ で定義されます。

| 要素         | 記号          | 意味                                                    |
| ------------ | ------------- | ------------------------------------------------------- |
| **標本空間** | $\Omega$      | 考えうるすべての結果の集合                              |
| **事象族**   | $\mathcal{F}$ | 「確率を測ることができる」事象の集合（$\sigma$-加法族） |
| **確率測度** | $P$           | 各事象に 0 以上 1 以下の数を割り当てる関数              |

**例（コイン投げ）**：
- $\Omega = \{表, 裏\}$
- $\mathcal{F} = \{\emptyset, \{表\}, \{裏\}, \Omega\}$
- $P(\{表\}) = P(\{裏\}) = 0.5$

**例（サイコロ）**：
- $\Omega = \{1, 2, 3, 4, 5, 6\}$
- $P(\{i\}) = 1/6$（$i = 1, \ldots, 6$）

### $\sigma$-加法族（上級者向け）

事象族 $\mathcal{F}$ は次の条件を満たします。

1. $\Omega \in \mathcal{F}$
2. $A \in \mathcal{F}$ ならば $A^c \in \mathcal{F}$（補集合も含む）
3. $A_1, A_2, \ldots \in \mathcal{F}$ ならば $\bigcup_{i=1}^{\infty} A_i \in \mathcal{F}$（可算和も含む）

※実用上、ルベーグ積分や測度論の厳密な知識は MCMC の理解には必須ではありません。確率を「面積」や「体積」のように考え、公理を満たす「測度」として扱えることを知っておけば十分です。

### 確率の基本性質（導かれる定理）

- $P(\emptyset) = 0$
- $P(A^c) = 1 - P(A)$
- $P(A \cup B) = P(A) + P(B) - P(A \cap B)$（一般の場合）
- $A \subseteq B$ ならば $P(A) \leq P(B)$

---

## 1.1.2 条件付き確率とベイズの定理

### 条件付き確率の定義

**事象 $B$ が起こったときの、事象 $A$ の条件付き確率**は次で定義されます。

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)} \quad (P(B) > 0)$$

直感的には、「$B$ が起きたという情報を考慮したときの、$A$ が起きる確率」です。

**例**：袋に赤玉 3 個、白玉 2 個入っている。2 個続けて取り出すとき、2 個目が赤である確率を、1 個目が赤だった場合と白だった場合に分けて考える。

- $P(\text{2個目が赤} \mid \text{1個目が赤}) = 2/4 = 1/2$
- $P(\text{2個目が赤} \mid \text{1個目が白}) = 3/4$

### 乗法定理

$P(B) > 0$ のとき、

$$P(A \cap B) = P(B) \cdot P(A \mid B) = P(A) \cdot P(B \mid A)$$

一般に、$P(A_1 \cap \cdots \cap A_{n-1}) > 0$ のとき、

$$P(A_1 \cap A_2 \cap \cdots \cap A_n) = P(A_1) \cdot P(A_2 \mid A_1) \cdot P(A_3 \mid A_1 \cap A_2) \cdots P(A_n \mid A_1 \cap \cdots \cap A_{n-1})$$

### 事象の独立性

事象 $A$ と $B$ が**独立**であるとは、

$$P(A \cap B) = P(A) \cdot P(B)$$

が成り立つこと。このとき $P(A \mid B) = P(A)$ となる（$B$ の情報は $A$ の確率に影響しない）。

### 全確率の公式（Law of Total Probability）

事象族 $\{B_1, B_2, \ldots, B_n\}$ が**分割**（排反かつ全体で $\Omega$ を覆う）であるとき、

$$P(A) = \sum_{i=1}^{n} P(A \cap B_i) = \sum_{i=1}^{n} P(B_i) \cdot P(A \mid B_i)$$

連続の場合：確率密度 $p(\theta)$ をもつパラメータ $\theta$ に対して、
$$P(A) = \int P(A \mid \theta) \, p(\theta) \, d\theta$$

### ベイズの定理（Bayes' Theorem）

$P(B) > 0$ のとき、

$$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$$

**慣用の記法**（統計・MCMC で重要）：
- $P(A)$：**事前確率**（prior）
- $P(B \mid A)$：**尤度**（likelihood）
- $P(A \mid B)$：**事後確率**（posterior）
- $P(B)$：**周辺確率**（marginal）、または正規化定数

$$P(\text{事後}) = \frac{P(\text{尤度}) \times P(\text{事前})}{P(\text{周辺})}$$

**連続版**（パラメータ $\theta$、データ $y$）：
$$p(\theta \mid y) = \frac{p(y \mid \theta) \, p(\theta)}{p(y)} = \frac{p(y \mid \theta) \, p(\theta)}{\int p(y \mid \theta) \, p(\theta) \, d\theta}$$

分母の積分がしばしば計算困難であり、これが MCMC が必要になる主要な理由の一つです。

---

## 1.1.3 確率分布（離散・連続）

### 確率変数

**確率変数** $X$ は、標本空間 $\Omega$ から実数 $\mathbb{R}$（または $\mathbb{R}^d$）への関数です。各結果 $\omega \in \Omega$ に実数 $X(\omega)$ を対応させます。

- **離散確率変数**：取りうる値が有限または可算無限
- **連続確率変数**：取りうる値が連続（区間など）

### 離散確率分布

離散確率変数 $X$ の**確率質量関数（PMF）**は
$$p(x) = P(X = x) \geq 0, \quad \sum_x p(x) = 1$$

**累積分布関数（CDF）**：
$$F(x) = P(X \leq x) = \sum_{t \leq x} p(t)$$

**主要な離散分布**：

| 分布         | PMF                                 | パラメータ    | 期待値    |
| ------------ | ----------------------------------- | ------------- | --------- |
| ベルヌーイ   | $p^x(1-p)^{1-x}$                    | $p \in [0,1]$ | $p$       |
| 二項         | $\binom{n}{x}p^x(1-p)^{n-x}$        | $n, p$        | $np$      |
| ポアソン     | $\frac{\lambda^x e^{-\lambda}}{x!}$ | $\lambda > 0$ | $\lambda$ |
| 一様（離散） | $1/n$                               | $n$           | $(n+1)/2$ |

### 連続確率分布

連続確率変数 $X$ の**確率密度関数（PDF）**は
$$f(x) \geq 0, \quad \int_{-\infty}^{\infty} f(x) \, dx = 1$$

このとき、$P(a \leq X \leq b) = \int_a^b f(x) \, dx$

**累積分布関数**：
$$F(x) = P(X \leq x) = \int_{-\infty}^{x} f(t) \, dt$$

密度と CDF の関係：$f(x) = \frac{d}{dx} F(x)$（$F$ が微分可能な点で）

**主要な連続分布**：

| 分布     | 密度                                                                                   | パラメータ          | support       |
| -------- | -------------------------------------------------------------------------------------- | ------------------- | ------------- |
| 一様     | $\frac{1}{b-a}$                                                                        | $a < b$             | $[a,b]$       |
| 正規     | $\frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$          | $\mu, \sigma^2$     | $\mathbb{R}$  |
| 指数     | $\lambda e^{-\lambda x}$                                                               | $\lambda > 0$       | $[0, \infty)$ |
| ベータ   | $\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)} x^{\alpha-1}(1-x)^{\beta-1}$ | $\alpha, \beta > 0$ | $[0,1]$       |
| ガンマ   | $\frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha-1} e^{-\beta x}$                        | $\alpha, \beta > 0$ | $(0,\infty)$  |
| 逆ガンマ | 適切な変数変換で定義                                                                   | $\alpha, \beta > 0$ | $(0,\infty)$  |

※ベイズ統計では、事前分布としてベータ分布・ガンマ分布・逆ガンマ分布が頻繁に用いられます。

---

## 1.1.4 期待値・分散・共分散

### 期待値（平均）

**離散**：$E[X] = \sum_x x \cdot p(x)$

**連続**：$E[X] = \int_{-\infty}^{\infty} x \, f(x) \, dx$

**性質**：
- $E[aX + b] = a E[X] + b$
- $E[X + Y] = E[X] + E[Y]$
- $X, Y$ が独立なら $E[XY] = E[X] E[Y]$

### 分散と標準偏差

$$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$
$$\sigma = \sqrt{\text{Var}(X)}$$

**性質**：
- $\text{Var}(aX + b) = a^2 \text{Var}(X)$
- $X, Y$ が独立なら $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y)$

### 共分散と相関係数

$$\text{Cov}(X, Y) = E[(X - E[X])(Y - E[Y])] = E[XY] - E[X]E[Y]$$

**相関係数**：
$$\rho(X, Y) = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

- $\rho = 0$：無相関（独立なら無相関だが、逆は一般に成り立たない）
- $\rho = 1$：完全な正の線形関係
- $\rho = -1$：完全な負の線形関係

**性質**：
- $\text{Cov}(X, X) = \text{Var}(X)$
- $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\text{Cov}(X, Y)$
- 独立なら $\text{Cov}(X, Y) = 0$

### モーメント

$k$ 次モーメント：$E[X^k]$

$k$ 次中心モーメント：$E[(X - E[X])^k]$

- 1 次：期待値
- 2 次中心：分散
- 3 次中心：歪度（skewness）
- 4 次中心：尖度（kurtosis）

---

## 1.1.5 多変量正規分布とその性質

### 多変量正規分布の定義

$d$ 次元確率ベクトル $\mathbf{X} = (X_1, \ldots, X_d)^\top$ が**多変量正規分布** $\mathcal{N}_d(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ に従うとき、その密度は

$$f(\mathbf{x}) = \frac{1}{(2\pi)^{d/2} |\boldsymbol{\Sigma}|^{1/2}} \exp\left( -\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu}) \right)$$

- $\boldsymbol{\mu} \in \mathbb{R}^d$：平均ベクトル
- $\boldsymbol{\Sigma}$：$d \times d$ の共分散行列（対称・正定値）
- $|\boldsymbol{\Sigma}|$：行列式

### 主要な性質

1. **周辺分布**：$X_i$ は 1 変量正規 $\mathcal{N}(\mu_i, \Sigma_{ii})$ に従う。
2. **条件付き分布**：$\mathbf{X}$ を $(\mathbf{X}_1^\top, \mathbf{X}_2^\top)^\top$ に分けたとき、$\mathbf{X}_2$ を与えた下での $\mathbf{X}_1$ の条件付き分布も正規分布。平均と共分散はブロック表現から解析的に書ける。
3. **線形変換**：$\mathbf{Y} = \mathbf{A}\mathbf{X} + \mathbf{b}$ なら $\mathbf{Y} \sim \mathcal{N}(\mathbf{A}\boldsymbol{\mu} + \mathbf{b}, \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top)$
4. **独立と無相関の一致**：正規分布では、無相関 $\Leftrightarrow$ 独立

### MCMC との関連

- 事後分布の局所的な近似に多変量正規がよく用いられる（ラプラス近似など）。
- HMC（ハミルトニアン・モンテカルロ）では、質量行列として共分散行列（またはその逆）を用いることが多い。
- パラメータ間の相関が強いと、MCMC の混合が悪くなる。その診断・改善に共分散構造の理解が役立つ。

---

## 1.1.6 大数の法則と中心極限定理

### 大数の法則（Law of Large Numbers）

$X_1, X_2, \ldots$ を独立同分布（i.i.d.）とし、$E[X_1] = \mu$ とする。

**大数の強法則**：
$$\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i \xrightarrow{\text{a.s.}} \mu \quad (n \to \infty)$$

**大数の弱法則**：
$$\bar{X}_n \xrightarrow{P} \mu \quad (n \to \infty)$$

つまり、サンプル平均は真の期待値に収束する。モンテカルロ法では、サンプル平均で期待値を近似するという考え方の理論的根拠になっています。

### 中心極限定理（Central Limit Theorem）

$X_1, X_2, \ldots$ を i.i.d.、$E[X_1] = \mu$、$\text{Var}(X_1) = \sigma^2 < \infty$ とする。

$$\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1) \quad (n \to \infty)$$

あるいは、$\sqrt{n}(\bar{X}_n - \mu) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$

**含意**：標本サイズが大きいとき、標本平均の分布は正規分布で近似できる。推定の不確実性を正規近似で評価する際の根拠となります。

### モンテカルロ誤差

$h(X)$ の期待値 $\mu_h = E[h(X)]$ をモンテカルロ推定
$$\hat{\mu}_h = \frac{1}{n} \sum_{i=1}^{n} h(X_i)$$
で近似するとき、中心極限定理より
$$\sqrt{n}(\hat{\mu}_h - \mu_h) \xrightarrow{d} \mathcal{N}(0, \sigma_h^2), \quad \sigma_h^2 = \text{Var}(h(X))$$

標準誤差は $\sigma_h / \sqrt{n}$ 程度。MCMC では $X_i$ が独立でないため、**有効サンプルサイズ（ESS）**を用いて同等の効果を持つサンプル数を評価します。

---

## まとめ：MCMC 学習への橋渡し

本節で学んだ確率論の概念は、MCMC において次のように使われます。

| 概念                 | MCMC での役割                                      |
| -------------------- | -------------------------------------------------- |
| 確率空間・測度       | 事後分布を「測る」対象の数学的定式化               |
| 条件付き確率・ベイズ | 事後分布 $p(\theta \mid y)$ の定義と推定目標       |
| 確率分布             | 事前・尤度・事後分布の表現                         |
| 期待値・分散・共分散 | 事後要約、診断（ESS など）、提案分布の設計         |
| 多変量正規           | 近似、質量行列、相関の診断                         |
| 大数の法則・CLT      | サンプル平均の一致性・漸近正規性、モンテカルロ誤差 |

次の節（1.2 ベイズ推定入門）では、これらの確率概念をベイズ推定の文脈で統合し、MCMC が必要となる「計算困難性」の具体像を学びます。
