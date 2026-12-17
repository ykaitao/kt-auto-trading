# Development results

The price-only LightGBM candidate improved mean one-session quantile loss relative to rolling returns by 0.000128 across 2,004 matched fund dates. The paired 10-session block bootstrap interval for improvement was 0.000053 to 0.000215. Independent and joint forests both had intervals spanning zero versus rolling. The [procedure](operations.md) used public daily proxies and model revision 4d51539 with development targets from December 2, 2021 through November 28, 2025. Panel SHA-256 was 974b6483112e69fd4d9997478429636215cf5f326d32a28129d0144f33d6343f.

| Fund | Horizon | Sessions | Open coverage | Close coverage |
| --- | ---: | ---: | ---: | ---: |
| TQQQ | 1 | 1002 | 79.0% | 77.7% |
| UPRO | 1 | 1002 | 76.2% | 75.4% |
| TQQQ | 2 | 1001 | 78.3% | 78.8% |
| UPRO | 2 | 1001 | 76.5% | 76.3% |
| TQQQ | 5 | 998 | 73.8% | 77.1% |
| UPRO | 5 | 998 | 73.4% | 75.9% |

Coverage fell short of 80%. The four geopolitical records produced no measurable one-session improvement. Sparse coverage prevents a conclusion about news. Historical NAV release times were unknown so there was no usable NAV signal.

The simulated forecast rule gained 8.75% cumulatively with a 7.28% maximum drawdown. Doubling costs reduced the gain to 4.26%. Buy and hold gained 19.42% with a 25.29% drawdown. Always trading intraday lost 7.74%. These results use proxy prices and a model selected on the same validation period. They do not establish an executable edge.

**No-go for broker use.** The final year remains sealed until data verification. The offline drill exercised rejection, restart, partial fill, timeout, disabled strategy and manual halt. A timeout left one outstanding simulated order and halted further submissions.
