# 付録 C 用語集（Glossary）

## C.1 英日対照用語集

| 英語                             | 日本語                         | 説明                                     |
| -------------------------------- | ------------------------------ | ---------------------------------------- |
| Acceptance probability           | 受理確率                       | MH で候補を受け入れる確率                |
| Adapt_delta                      | adapt_delta                    | Stan の目標受理率パラメータ              |
| Adaptive MCMC                    | 適応的 MCMC                    | 提案分布などをデータから学習する MCMC    |
| Approximate Bayesian Computation | 近似ベイズ計算（ABC）          | 尤度を使わずシミュレーションと距離で近似 |
| Autocorrelation                  | 自己相関                       | サンプル列内の時系列的な相関             |
| Automatic differentiation        | 自動微分                       | プログラムから勾配を自動計算             |
| Burn-in                          | バーンイン / ウォームアップ    | 初期の捨てるサンプル区間                 |
| Central limit theorem            | 中心極限定理                   | 標本平均の漸近的正規性                   |
| Chain                            | チェーン                       | MCMC のサンプル列 1 本                   |
| Conjugate prior                  | 共役事前分布                   | 事後が同じ分布族になる事前               |
| Credible interval                | 信用区間                       | 事後分布に基づく区間推定                 |
| Detailed balance                 | 詳細釣り合い                   | 推移の平衡条件                           |
| Divergent transition             | 発散遷移                       | NUTS で数値的に不安定になったステップ    |
| Effective sample size (ESS)      | 有効サンプルサイズ             | 実質的な独立サンプル数                   |
| Ergodic                          | エルゴード的                   | 時間平均が空間平均に収束                 |
| Full conditional                 | 完全条件付き分布               | 他の全パラメータを固定したときの条件付き |
| Gelman-Rubin (R̂)                 | Gelman-Rubin 統計量            | 収束診断の指標                           |
| Gibbs sampling                   | ギブスサンプリング             | 条件付き分布から順次サンプリング         |
| Hamiltonian Monte Carlo (HMC)    | ハミルトニアン・モンテカルロ   | 勾配を使う MCMC                          |
| Hyperparameter                   | ハイパーパラメータ             | 事前分布のパラメータ                     |
| Importance sampling              | 重要度サンプリング             | 重み付きで分布を近似                     |
| Improper prior                   | 不適切事前分布                 | 積分が有限でない事前                     |
| Irreducible                      | 既約                           | 任意の状態から任意の状態へ到達可能       |
| Leapfrog                         | リープフロッグ                 | HMC の数値積分法                         |
| Likelihood                       | 尤度                           | データの確率（密度）                     |
| Marginal likelihood              | 周辺尤度                       | 正規化定数                               |
| Markov chain                     | マルコフ連鎖                   | 1 ステップ前だけに依存する確率過程       |
| Mass matrix                      | 質量行列                       | HMC の運動量の共分散                     |
| Metropolis-Hastings (MH)         | メトロポリス・ヘイスティングス | 提案と受理で推移する MCMC                |
| No-U-Turn Sampler (NUTS)         | NUTS                           | ステップ数を自動決定する HMC             |
| Non-centered parameterization    | 非中心化パラメータ化           | 階層モデルでの再パラメータ化             |
| Posterior                        | 事後分布                       | データ観測後のパラメータの分布           |
| Prior                            | 事前分布                       | データ観測前のパラメータの分布           |
| Proposal distribution            | 提案分布                       | 候補を生成する分布                       |
| R̂ (R-hat)                        | R̂                              | Gelman-Rubin 統計量                      |
| Sequential Monte Carlo (SMC)     | 逐次モンテカルロ               | 粒子を逐次更新する手法                   |
| Slice sampling                   | スライスサンプリング           | 補助変数を使う MCMC                      |
| Stationary distribution          | 定常分布                       | 推移の不変分布                           |
| Thinning                         | 間引き                         | サンプルを一定間隔で取り出す             |
| Trace plot                       | トレースプロット               | 反復 vs サンプル値のプロット             |
| Tree depth                       | 木の深さ                       | NUTS の trajectory の深さ                |
| Variational inference (VI)       | 変分推論                       | 近似分布の最適化                         |
| Warm-up                          | ウォームアップ                 | burn-in と同義（Stan の用語）            |
| Weakly informative prior         | 弱情報事前分布                 | 妥当な範囲を示すが柔軟性を残す事前       |

---

## C.2 略語一覧

| 略語 | 正式名称                                | 日本語                           |
| ---- | --------------------------------------- | -------------------------------- |
| ABC  | Approximate Bayesian Computation        | 近似ベイズ計算                   |
| AD   | Automatic Differentiation               | 自動微分                         |
| BUGS | Bayesian Inference Using Gibbs Sampling | —                                |
| CrI  | Credible Interval                       | 信用区間                         |
| DDM  | Drift Diffusion Model                   | ドリフト拡散モデル               |
| DIC  | Deviance Information Criterion          | 偏差情報量基準                   |
| ELBO | Evidence Lower Bound                    | 証拠下界                         |
| ESS  | Effective Sample Size                   | 有効サンプルサイズ               |
| ESJD | Expected Squared Jump Distance          | 期待平方ジャンプ距離             |
| GLM  | Generalized Linear Model                | 一般化線形モデル                 |
| HMC  | Hamiltonian Monte Carlo                 | ハミルトニアン・モンテカルロ     |
| JAGS | Just Another Gibbs Sampler              | —                                |
| LOO  | Leave-One-Out (Cross-Validation)        | 一-out 交差検証                  |
| MAP  | Maximum A Posteriori                    | 最大事後確率                     |
| MCMC | Markov Chain Monte Carlo                | マルコフ連鎖モンテカルロ         |
| MH   | Metropolis-Hastings                     | メトロポリス・ヘイスティングス   |
| NUTS | No-U-Turn Sampler                       | —                                |
| PPC  | Posterior Predictive Check              | 事後予測チェック                 |
| PSIS | Pareto-Smoothed Importance Sampling     | パレート平滑化重要度サンプリング |
| RWM  | Random Walk Metropolis                  | ランダムウォーク Metropolis      |
| SGLD | Stochastic Gradient Langevin Dynamics   | 確率的勾配ランジュバン dynamics  |
| SMC  | Sequential Monte Carlo                  | 逐次モンテカルロ                 |
| WAIC | Widely Applicable Information Criterion | 汎化情報量基準                   |
| VI   | Variational Inference                   | 変分推論                         |
