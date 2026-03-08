# 10.2 モデル比較

本節では、複数のベイズモデルを比較する方法を学びます。対数周辺尤度、ベイズ因子、LOO-CV と WAIC、そしてベイズモデル平均を扱います。いずれも MCMC で得た事後サンプルを活用できる重要な手法です。

---

## 10.2.1 対数周辺尤度

### 定義

**周辺尤度**（marginal likelihood）、または**正規化定数**は

$$p(\mathbf{y}) = \int p(\mathbf{y} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta}) \, d\boldsymbol{\theta}$$

で与えられます。モデル $M$ を明示するときは $p(\mathbf{y} \mid M)$ と書きます。

- **対数周辺尤度**：$\log p(\mathbf{y}) = \log p(\mathbf{y} \mid M)$
- データが与えられたとき、そのモデルがデータをどれだけ「説明」しているかを表す
- 値が大きいほど、そのモデルがデータに適合している（ただし過適合の可能性は別途検討が必要）

### 計算の困難さ

- 積分が高次元で、解析的に求まらないことが多い
- MCMC は $p(\boldsymbol{\theta} \mid \mathbf{y}) \propto p(\mathbf{y} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta})$ からのサンプリングはできるが、$p(\mathbf{y})$ そのものは直接与えない

### 推定方法（MCMC との組み合わせ）

| 手法               | 概要                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| **調和平均**       | 事後サンプルを用いた単純な推定量。分散が大きく、実務では推奨されにくい                         |
| **正規化定数推定** | 複数の MCMC 実行や bridge sampling、annealed importance sampling などで $p(\mathbf{y})$ を推定 |
| **PSIS-LOO**       | 次の 10.2.3 で扱う。周辺尤度そのものではないが、予測性能の指標として実用的                     |

実務では、対数周辺尤度の直接推定は計算コストが高いため、LOO-CV や WAIC を代用することが多いです。

---

## 10.2.2 ベイズ因子

### 定義

2 つのモデル $M_1$ と $M_2$ を比較するとき、**ベイズ因子**（Bayes factor）は

$$\text{BF}_{12} = \frac{p(\mathbf{y} \mid M_1)}{p(\mathbf{y} \mid M_2)} = \frac{\displaystyle\int p(\mathbf{y} \mid \boldsymbol{\theta}_1, M_1) \, p(\boldsymbol{\theta}_1 \mid M_1) \, d\boldsymbol{\theta}_1}{\displaystyle\int p(\mathbf{y} \mid \boldsymbol{\theta}_2, M_2) \, p(\boldsymbol{\theta}_2 \mid M_2) \, d\boldsymbol{\theta}_2}$$

で定義されます。周辺尤度の比です。

### 解釈

- $\text{BF}_{12} > 1$：データは $M_1$ を $M_2$ より支持する
- $\text{BF}_{12} < 1$：データは $M_2$ を $M_1$ より支持する
- しばしば Jeffreys の基準などで「弱い・中程度・強い証拠」として解釈される

### 事前分布への依存

- ベイズ因子は**事前分布に強く依存**する
- 不適切事前や非常に拡散した事前を使うと、ベイズ因子が不定になったり、解釈が難しくなったりする
- 事前を変えると結論が変わることがあるため、感度分析が推奨される

### 計算

- 各モデルの周辺尤度 $p(\mathbf{y} \mid M_1)$、$p(\mathbf{y} \mid M_2)$ を推定し、その比をとる
- bridge sampling や nested sampling などで周辺尤度を推定する方法がある
- 実務では、LOO-CV や WAIC による**予測性能の比較**をベイズ因子の代わりに使うことも多い

---

## 10.2.3 LOO-CV と WAIC（MCMC との組み合わせ）

### LOO-CV（Leave-One-Out Cross-Validation）

**LOO-CV** は、各観測 $i$ を 1 つ抜いたデータでモデルを学習し、その観測の予測誤差を評価する手法です。

- **目標**：$\displaystyle \text{ELPD}_{\text{loo}} = \sum_{i=1}^{n} \log p(y_i \mid \mathbf{y}_{-i})$（対数予測密度の和）
- 各 $p(y_i \mid \mathbf{y}_{-i})$ は、$i$ を除いたデータで学習した事後から $y_i$ を予測するときの密度

### PSIS-LOO（Pareto-Smoothed Importance Sampling LOO）

- 各 $i$ について事後分布からサンプルを取る代わりに、**全データで学習した事後サンプル**を重要度サンプリングで再利用する
- 重みが極端になる観測を Pareto 分布で平滑化し、安定性を向上（**Pareto $k$** で診断）
- MCMC の事後サンプル $\boldsymbol{\theta}^{(s)}$ と対数尤度 $p(y_i \mid \boldsymbol{\theta}^{(s)})$ があれば計算可能

### WAIC（Widely Applicable Information Criterion）

**WAIC** は、事後分布に基づく予測性能の近似指標です。

$$\text{WAIC} = -2 \left( \text{lppd} - p_{\text{WAIC}} \right)$$

- **lppd**（log pointwise predictive density）：
  $$\text{lppd} = \sum_{i=1}^{n} \log \left( \frac{1}{S} \sum_{s=1}^{S} p(y_i \mid \boldsymbol{\theta}^{(s)}) \right)$$
- **$p_{\text{WAIC}}$**：有効パラメータ数（罰則項）。事後分散などで推定

値が小さいほど予測性能が良いと解釈します（AIC と同様のスケール）。

### MCMC との組み合わせ

- 事後サンプル $\boldsymbol{\theta}^{(1)}, \ldots, \boldsymbol{\theta}^{(S)}$ が得られていれば、各 $i$ について $p(y_i \mid \boldsymbol{\theta}^{(s)})$ を計算できる
- これらを集約して lppd、$p_{\text{WAIC}}$、LOO の重みを計算
- Stan の `loo` パッケージ（R）、`arviz`（Python）などで MCMC 出力から直接計算可能

### LOO と WAIC の比較

| 項目       | LOO-CV                               | WAIC                 |
| ---------- | ------------------------------------ | -------------------- |
| 理論的根拠 | 交差検証                             | 漸近的に LOO と一致  |
| 計算       | 重要度サンプリング（PSIS）で効率化   | 事後サンプルから直接 |
| 診断       | Pareto $k$ で不安定な観測を検出      | 特になし             |
| 実務       | 両方使うことも多い。LOO がやや汎用的 |                      |

---

## 10.2.4 ベイズモデル平均

### 考え方

**ベイズモデル平均**（Bayesian Model Averaging, BMA）は、単一のモデルを選ぶのではなく、複数のモデル $M_1, \ldots, M_K$ を**確率的に重みづけて平均**するアプローチです。

- モデル選択の不確実性を明示的に扱う
- 予測や推定において、複数モデルの事後を加重平均する

### 事後モデル確率

データ $\mathbf{y}$ の下で、モデル $M_k$ の事後確率は

$$p(M_k \mid \mathbf{y}) = \frac{p(\mathbf{y} \mid M_k) \, p(M_k)}{\sum_{j=1}^{K} p(\mathbf{y} \mid M_j) \, p(M_j)}$$

- $p(M_k)$：モデル $M_k$ の事前確率（等価に $1/K$ とすることも多い）
- $p(\mathbf{y} \mid M_k)$：モデル $M_k$ の周辺尤度

### BMA による予測

関心のある量 $Q$（例：新しい観測の予測、パラメータの関数）について、

$$p(Q \mid \mathbf{y}) = \sum_{k=1}^{K} p(Q \mid \mathbf{y}, M_k) \, p(M_k \mid \mathbf{y})$$

- 各モデルでの事後予測 $p(Q \mid \mathbf{y}, M_k)$ を、事後モデル確率 $p(M_k \mid \mathbf{y})$ で重みづけて平均

### 実装のポイント

- 各モデルに対して MCMC で事後サンプルを取得
- 各モデルの周辺尤度 $p(\mathbf{y} \mid M_k)$ を推定し、$p(M_k \mid \mathbf{y})$ を計算
- 予測時は、各モデルの事後サンプルから $Q$ を生成し、$p(M_k \mid \mathbf{y})$ に応じた重みで混合

### 限界と注意点

- 候補モデルが多くなると、周辺尤度の推定と計算コストが増大
- 事前分布やモデル族の選び方に結果が依存する
- 実務では、候補モデルを少数に絞り、BMA と単一モデル選択の両方を検討することがある

---

## まとめ：10.2 のポイント

| 項目             | 内容                                                                   |
| ---------------- | ---------------------------------------------------------------------- |
| 対数周辺尤度     | モデルのデータ適合度。直接計算は困難だが、bridge sampling 等で推定可能 |
| ベイズ因子       | 2 モデルの周辺尤度の比。事前に敏感                                     |
| LOO-CV / WAIC    | 予測性能の近似指標。MCMC 事後サンプルから計算可能。実務で広く利用      |
| ベイズモデル平均 | 複数モデルを事後モデル確率で重みづけして予測・推定                     |

11 節では、**実装テクニック**（数値計算、計算効率化）を扱います。
