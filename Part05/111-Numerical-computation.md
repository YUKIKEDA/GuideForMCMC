# 11.1 数値計算

本節では、MCMC 実装における**数値計算のテクニック**を学びます。対数変換の活用、数値安定な受理確率の計算、自動微分（HMC/NUTS での必須要素）、そして勾配の解析的導出と数値微分の比較を扱います。9.3 で学んだ数値安定性の背景を踏まえ、実装面に焦点を当てます。

---

## 11.1.1 対数変換の活用

### なぜ対数か

MCMC では、事後密度 $\pi(\boldsymbol{\theta})$ やその比を計算します。積の形
$$\pi(\boldsymbol{\theta}) \propto p(\mathbf{y} \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta}) = \prod_i p(y_i \mid \boldsymbol{\theta}) \cdot p(\boldsymbol{\theta})$$
をそのまま計算すると、$n$ が大きいときオーバーフローやアンダーフローが発生します（9.3.1 参照）。

**対数**に変換すると、積が和になり、数値的に安定します。
$$\log \pi(\boldsymbol{\theta}) = \text{const} + \sum_i \log p(y_i \mid \boldsymbol{\theta}) + \log p(\boldsymbol{\theta})$$

### 実装上の指針

- **常に $\log \pi$ を返す**：`log_prob`、`log_posterior` など、対数密度を返す関数を実装する
- **尤度の和**：$\log L = \sum_i \log p(y_i \mid \boldsymbol{\theta})$。各項は通常 $[-20, 0]$ 程度の範囲に収まり、和もオーバーフローしにくい
- **事前の加算**：$\log \pi = \log L + \log p(\boldsymbol{\theta})$。事前が非常に裾が重い場合は、$\log p(\boldsymbol{\theta})$ が $-\infty$ に近づく場合があり、事前の選択を見直す必要がある

### log-sum-exp の使用場面

正規化や確率の和を計算するとき、$\log \sum_i e^{x_i}$ が必要になります。

$$\log \sum_i e^{x_i} = \max_j x_j + \log \sum_i e^{x_i - \max_j x_j}$$

- ソフトマックス、混合分布の対数密度、周辺化などで使う
- `max` を引くことで指数の引数を 0 以下にし、オーバーフローを防ぐ
- 多くの数値計算ライブラリに `logsumexp` が用意されている（NumPy、SciPy、Stan など）

### パラメータの制約と変換

- 制約付きパラメータ（正値、$[0,1]$ など）は、**無制約空間**でサンプリングし、変換で元の空間に戻す
- 例：$\sigma > 0$ に対して $\zeta = \log \sigma$ とし、$\zeta \in \mathbb{R}$ でサンプリング。ヤコビアンは $|d\sigma/d\zeta| = e^\zeta = \sigma$ であり、$\log \pi_{\text{unconst}}(\zeta) = \log \pi_{\text{const}}(\sigma) + \zeta$
- 対数空間での計算と変数変換は、HMC や NUTS でも重要（11.3.4 で詳述）

---

## 11.1.2 数値安定な受理確率の計算

### MH の受理確率

受理確率は
$$\alpha = \min\left(1, \frac{\pi(\theta^*) \, q(\theta \mid \theta^*)}{\pi(\theta) \, q(\theta^* \mid \theta)}\right) = \min(1, r)$$

比 $r$ をそのまま計算すると、分子・分母が 0 や Inf に近づき不安定になります。

### 対数空間での計算

$$r = \exp\left( \log \pi(\theta^*) + \log q(\theta \mid \theta^*) - \log \pi(\theta) - \log q(\theta^* \mid \theta) \right)$$

- **$\log r$ を計算**：$\log r = \log \pi(\theta^*) - \log \pi(\theta) + \log q(\theta \mid \theta^*) - \log q(\theta^* \mid \theta)$
- 4 つの対数密度の加減のみで、オーバーフロー・アンダーフローを回避

### 受理判定（exp を避ける）

- $\alpha = \min(1, r)$ なので、$r \geq 1$ なら受理
- $r < 1$ のとき、$u \sim \text{Uniform}(0,1)$ に対して $\alpha \geq u$ なら受理、すなわち $r \geq u$ なら受理
- 両辺の対数を取ると：$\log r \geq \log u$
- $\log u$ は負の値。`np.log(np.random.rand())` で得られる
- **exp を陽に計算しない**：$r$ が $10^{-300}$ など極端に小さいとき、`exp(log_r)` はアンダーフローするが、判定は `log_r >= log_u` で行えるため問題ない

### 実装例（擬似コード）

```text
log_r = log_pi(theta_star) - log_pi(theta) + log_q(theta | theta_star) - log_q(theta_star | theta)
if log_r >= 0:
    accept = True
else:
    accept = (np.log(np.random.rand()) <= log_r)
```

### HMC の受理確率

$\alpha = \min(1, \exp(-\Delta H))$ で、$\Delta H = H(\theta^*, p^*) - H(\theta, p)$。

- $\Delta H$ が大きいと $\exp(-\Delta H)$ がアンダーフロー
- 同様に `log_alpha = min(0, -ΔH)` とし、`log(u) <= log_alpha` で受理判定

---

## 11.1.3 自動微分の活用（HMC/NUTS）

### なぜ勾配が必要か

HMC と NUTS では、**ポテンシャルエネルギー** $U(\boldsymbol{\theta}) = -\log \pi(\boldsymbol{\theta})$ の**勾配** $\nabla U(\boldsymbol{\theta}) = -\nabla \log \pi(\boldsymbol{\theta})$ が必須です。

- リープフロッグ積分で $\mathbf{p}$ の更新に $\nabla U$ を使用
- 勾配が不正確だと、軌道が歪み、受理率の低下や数値不安定を招く

### 自動微分（Automatic Differentiation, AD）

**自動微分**は、プログラムで定義された関数から、**解析的に**勾配（および高階微分）を計算する技術です。

- **数値微分**：$(f(\theta + h) - f(\theta)) / h$。$h$ の選び方に敏感で、丸め誤差の影響を受けやすい
- **記号微分**：数式を手で微分。複雑なモデルでは式が膨大になる
- **自動微分**：計算グラフをたどり、連鎖律に従って偏導関数を組み立てる。数値的に安定で、計算コストは関数評価の定数倍程度

###  reverse-mode AD（バックプロパゲーション）

- 出力から入力に向かって偏導関数を伝播
- 出力が 1 つ（スカラー）で入力が多数のとき、**勾配を 1 回のパスで全成分求める**のに適している
- $\log \pi(\boldsymbol{\theta})$ はスカラー、$\boldsymbol{\theta}$ は $d$ 次元なので、reverse-mode が効率的
- Stan、PyTorch、JAX、TensorFlow などで実装されている

### Stan での利用

- Stan はユーザーが対数密度（と制約）を定義すると、**C++ の自動微分ライブラリ**で勾配を自動計算
- ユーザーは勾配を陽に書く必要がない
- HMC/NUTS のリープフロッグステップごとに $\nabla U$ が呼ばれ、自動微分で計算される

### 実装時の注意

- 対数密度の式が**微分可能**であること（`if` で分岐する場合、微分可能な近似に置き換えるなど）
- 離散パラメータは自動微分の対象外。周辺化するか、離散的な場合は別のサンプラーを検討

---

## 11.1.4 勾配の解析的導出 vs 数値微分

### 解析的勾配

**解析的勾配**は、数学的に導出した勾配の式をコードで実装する方法です。

**長所**：
- 計算が速く、メモリも節約できる
- 数値的に正確
- 実装が正しければ、自動微分と一致する

**短所**：
- 複雑なモデルでは導出が煩雑で、実装ミスが入りやすい
- モデルを変更するたびに勾配の式を更新する必要がある

### 数値微分

**前進差分**：$\frac{\partial f}{\partial \theta_j} \approx \frac{f(\boldsymbol{\theta} + h \mathbf{e}_j) - f(\boldsymbol{\theta})}{h}$

- $d$ 次元なら $d+1$ 回の関数評価が必要
- $h$ が小さいと丸め誤差、大きいと truncation error が支配的。$h \approx \sqrt{\epsilon} \, |\theta_j|$（$\epsilon$ はマシンイプシロン）などが経験的に使われる

**中心差分**：精度は上がるが、$2d$ 回の評価が必要

### 比較

| 手法     | 精度   | 計算コスト       | 実装の手間           |
| -------- | ------ | ---------------- | -------------------- |
| 解析的   | 高     | 低（1 回の評価） | 高                   |
| 数値微分 | 中〜低 | 高（$d$ 倍以上） | 低                   |
| 自動微分 | 高     | 低（定数倍）     | 低（ライブラリ依存） |

### 実務での推奨

- **Stan などを使う場合**：自動微分に任せるのが一般的。ユーザーは対数密度だけを書けばよい
- **自作 HMC を書く場合**：JAX、PyTorch、Autograd などで自動微分を利用するか、簡単なモデルなら解析的勾配を実装
- **数値微分**：デバッグ時に解析的・自動微分の結果と比較する用途には有効。本番のサンプリングには通常推奨されない（コストと精度の面で）

---

## まとめ：11.1 のポイント

| 項目         | 内容                                                                 |
| ------------ | -------------------------------------------------------------------- |
| 対数変換     | 積→和で安定化。$\log \pi$ を返す実装、log-sum-exp、変数変換での利用  |
| 受理確率     | 対数空間で $\log r$ を計算。`log(u) <= log_r` で判定し exp を避ける  |
| 自動微分     | HMC/NUTS で $\nabla U$ を効率的・正確に計算。Stan などで標準的に利用 |
| 解析 vs 数値 | 自動微分が実務の主流。解析的は速いが導出が大変。数値微分は検証用     |

11.2 節では、**計算効率化**（ベクトル化、並列化、事後予測の効率化、ミニバッチ MCMC）を扱います。
