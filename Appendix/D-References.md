# 付録 D 参考文献

本付録では、MCMC とベイズ推定の学習・研究に役立つ文献を整理します。

---

## D.1 教科書

### ベイズ統計・MCMC の総合

- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis* (3rd ed.). Chapman and Hall/CRC.
- McElreath, R. (2020). *Statistical Rethinking* (2nd ed.). Chapman and Hall/CRC.
- Lambert, B. (2018). *A Student's Guide to Bayesian Statistics*. SAGE.
- Kruschke, J. (2014). *Doing Bayesian Data Analysis* (2nd ed.). Academic Press.

### MCMC アルゴリズム

- Robert, C. P., & Casella, G. (2004). *Monte Carlo Statistical Methods* (2nd ed.). Springer.
- Brooks, S., Gelman, A., Jones, G., & Meng, X.-L. (Eds.) (2011). *Handbook of Markov Chain Monte Carlo*. Chapman and Hall/CRC.
- Liu, J. S. (2001). *Monte Carlo Strategies in Scientific Computing*. Springer.

### HMC・NUTS

- Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. *arXiv:1701.02434*.
- Neal, R. M. (2011). MCMC using Hamiltonian dynamics. In *Handbook of Markov Chain Monte Carlo* (pp. 113–162). Chapman and Hall/CRC.

---

## D.2 論文（古典・重要）

| 著者・年                 | 内容                                   |
| ------------------------ | -------------------------------------- |
| Metropolis et al. (1953) | Metropolis 法の提案                    |
| Hastings (1970)          | Metropolis-Hastings 法の一般化         |
| Geman & Geman (1984)     | ギブスサンプリング                     |
| Gelfand & Smith (1990)   | ベイズ統計への MCMC 応用               |
| Duane et al. (1987)      | ハイブリッドモンテカルロ（HMC の原型） |
| Neal (1996, 2011)        | HMC の統計学的定式化                   |
| Hoffman & Gelman (2014)  | NUTS                                   |
| Haario et al. (2001)     | 適応的 Metropolis                      |
| Geyer (1992)             | 実践的 MCMC                            |
| Gelman & Rubin (1992)    | 収束診断（R̂）                          |

---

## D.3 オンラインリソース

### Stan

- Stan ユーザーガイド：<https://mc-stan.org/docs/>
- Stan 例題集：<https://mc-stan.org/users/documentation/case-studies>
- Stan フォーラム：<https://discourse.mc-stan.org/>

### PyMC

- PyMC ドキュメント：<https://www.pymc.io/welcome.html>
- PyMC 例題：<https://www.pymc.io/projects/examples/>

### その他

- Michael Betancourt のブログ・講演（HMC の直感的理解）
- Andrew Gelman のブログ：<https://statmodeling.stat.columbia.edu/>
- Stan の case study シリーズ
