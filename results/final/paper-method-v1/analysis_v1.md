# Analysis (3072 rows from 11 files; 0 duplicate keys (0 with a different frac); 0 unparsable rows)

## F0on / F0on: 8 bases (144 missions)

commits ['29dc32c4']; settings ['{"connector": null, "exact_keys": true, "faults": "on", "p_dock": null, "t_dock": null}']

| method | n | mean frac | SD | tasks share | mean s | max s |
|---|---|---|---|---|---|---|
| alns-greedy | 144 | 0.6585 | 0.1073 | 0.742 | 253 | 1113 |
| splitmerge-rollout | 144 | 0.6530 | 0.1029 | 0.733 | 87 | 243 |
| alns-ssi-frozen | 144 | 0.6397 | 0.1025 | 0.714 | 114 | 589 |
| modular-menu-oracle | 144 | 0.6362 | 0.0931 | 0.713 | 0 | 0 |
| ssi | 144 | 0.6256 | 0.0970 | 0.694 | 2 | 8 |
| fixed-alns | 144 | 0.6226 | 0.1014 | 0.656 | 119 | 682 |
| splitmerge-greedy | 144 | 0.6042 | 0.0987 | 0.677 | 5 | 13 |
| singles | 144 | 0.4728 | 0.1085 | 0.608 | 1 | 2 |

| row | arm | comparator | n (planned) | Δ points | 95 % CI | SD | W/T/L | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| F1 | alns-greedy | ssi | 144 (–) | +3.29 | [+2.21, +4.30] | 6.41 | 104/2/38 | 0.0000 | (primary) |
| F1-fixed | alns-greedy | fixed-alns | 144 (–) | +3.59 | [+2.28, +4.82] | 7.71 | 105/1/38 | 0.0000 | (primary) |
| F1-fixed | alns-greedy | modular-menu-oracle | 144 (–) | +2.22 | [+1.25, +3.16] | 5.86 | 101/0/43 | 0.0000 | 0.0000 |
| F2 | alns-greedy | alns-ssi-frozen | 144 (–) | +1.88 | [+0.83, +2.86] | 6.24 | 93/2/49 | 0.0004 | (primary) |
| F3 | splitmerge-greedy | ssi | 144 (–) | -2.14 | [-3.09, -1.17] | 5.93 | 50/1/93 | 0.0000 | 0.0000 |
| F3 | splitmerge-rollout | splitmerge-greedy | 144 (–) | +4.89 | [+4.13, +5.64] | 4.72 | 127/1/16 | 0.0000 | 0.0000 |
| F3 | alns-greedy | splitmerge-rollout | 144 (–) | +0.54 | [-0.35, +1.39] | 5.42 | 84/1/59 | 0.2236 | 0.2236 |
| F3 | splitmerge-greedy | singles | 144 (–) | +13.14 | [+11.49, +14.85] | 10.38 | 128/0/16 | 0.0000 | 0.0000 |
| F3 | ssi | singles | 144 (–) | +15.28 | [+13.79, +16.78] | 9.08 | 137/2/5 | 0.0000 | 0.0000 |

Comparisons not in this group: alns-greedy vs menu-oracle; alns-greedy vs menu; alns-greedy vs itags; alns-greedy vs price-sm; reshape-ssi-known vs ssi; reshape-ssi-known vs menu-oracle; alns-greedy vs big-alns; alns-greedy vs mono-menu-oracle; alns-greedy-kit vs alns-ssi-frozen; alns-greedy vs alns-greedy-kit; splitmerge-greedy vs splitmerge-greedy-kit; splitmerge-greedy vs random-sm; random-sm vs singles; splitmerge-greedy-all vs splitmerge-greedy; alns-greedy-all vs alns-greedy

| method | faults | dock_aborts | shortfalls | broken | missing missions |
|---|---|---|---|---|---|
| alns-greedy | 0.26 | 0.00 | 0.22 | 0.97 | 0 [] |
| alns-ssi-frozen | 0.30 | 0.00 | 0.07 | 0.78 | 0 [] |
| fixed-alns | 0.28 | 0.00 | 0.13 | 0.37 | 0 [] |
| modular-menu-oracle | 0.28 | 0.00 | 0.06 | 0.77 | 0 [] |
| singles | 0.26 | 0.00 | 0.07 | 0.55 | 0 [] |
| splitmerge-greedy | 0.21 | 0.00 | 0.12 | 0.81 | 0 [] |
| splitmerge-rollout | 0.31 | 0.00 | 0.30 | 0.97 | 0 [] |
| ssi | 0.29 | 0.00 | 0.06 | 0.74 | 0 [] |

## F0onA / F0onA: 8 bases (144 missions)

commits ['29dc32c4']; settings ['{"connector": null, "exact_keys": true, "faults": "on", "p_dock": null, "t_dock": null}']

| method | n | mean frac | SD | tasks share | mean s | max s |
|---|---|---|---|---|---|---|
| mono-menu-oracle | 144 | 0.6594 | 0.0866 | 0.704 | 0 | 0 |
| alns-greedy | 144 | 0.6585 | 0.1073 | 0.742 | 253 | 1113 |
| splitmerge-rollout | 144 | 0.6530 | 0.1029 | 0.733 | 87 | 243 |
| fixed-alns | 144 | 0.6520 | 0.0999 | 0.711 | 121 | 910 |
| alns-ssi-frozen | 144 | 0.6397 | 0.1025 | 0.714 | 114 | 589 |
| modular-menu-oracle | 144 | 0.6362 | 0.0931 | 0.713 | 0 | 0 |
| ssi | 144 | 0.6256 | 0.0970 | 0.694 | 2 | 8 |
| big-alns | 144 | 0.6134 | 0.0985 | 0.576 | 32 | 169 |
| splitmerge-greedy | 144 | 0.6042 | 0.0987 | 0.677 | 5 | 13 |
| singles | 144 | 0.4728 | 0.1085 | 0.608 | 1 | 2 |

| row | arm | comparator | n (planned) | Δ points | 95 % CI | SD | W/T/L | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| F1 | alns-greedy | ssi | 144 (–) | +3.29 | [+2.21, +4.30] | 6.41 | 104/2/38 | 0.0000 | (primary) |
| F1-fixed | alns-greedy | fixed-alns | 144 (–) | +0.65 | [-0.44, +1.69] | 6.66 | 86/0/58 | 0.2360 | (primary) |
| F1-fixed | alns-greedy | big-alns | 144 (–) | +4.51 | [+3.18, +5.80] | 8.06 | 108/0/36 | 0.0000 | 0.0000 |
| F1-fixed | alns-greedy | mono-menu-oracle | 144 (–) | -0.09 | [-1.11, +0.89] | 6.18 | 76/1/67 | 0.8668 | 0.8668 |
| F1-fixed | alns-greedy | modular-menu-oracle | 144 (–) | +2.22 | [+1.25, +3.16] | 5.86 | 101/0/43 | 0.0000 | 0.0000 |
| F2 | alns-greedy | alns-ssi-frozen | 144 (–) | +1.88 | [+0.83, +2.86] | 6.24 | 93/2/49 | 0.0004 | (primary) |
| F3 | splitmerge-greedy | ssi | 144 (–) | -2.14 | [-3.09, -1.17] | 5.93 | 50/1/93 | 0.0000 | 0.0000 |
| F3 | splitmerge-rollout | splitmerge-greedy | 144 (–) | +4.89 | [+4.13, +5.64] | 4.72 | 127/1/16 | 0.0000 | 0.0000 |
| F3 | alns-greedy | splitmerge-rollout | 144 (–) | +0.54 | [-0.35, +1.39] | 5.42 | 84/1/59 | 0.2236 | 0.4472 |
| F3 | splitmerge-greedy | singles | 144 (–) | +13.14 | [+11.49, +14.85] | 10.38 | 128/0/16 | 0.0000 | 0.0000 |
| F3 | ssi | singles | 144 (–) | +15.28 | [+13.79, +16.78] | 9.08 | 137/2/5 | 0.0000 | 0.0000 |

Comparisons not in this group: alns-greedy vs menu-oracle; alns-greedy vs menu; alns-greedy vs itags; alns-greedy vs price-sm; reshape-ssi-known vs ssi; reshape-ssi-known vs menu-oracle; alns-greedy-kit vs alns-ssi-frozen; alns-greedy vs alns-greedy-kit; splitmerge-greedy vs splitmerge-greedy-kit; splitmerge-greedy vs random-sm; random-sm vs singles; splitmerge-greedy-all vs splitmerge-greedy; alns-greedy-all vs alns-greedy

| method | faults | dock_aborts | shortfalls | broken | missing missions |
|---|---|---|---|---|---|
| alns-greedy | 0.26 | 0.00 | 0.22 | 0.97 | 0 [] |
| alns-ssi-frozen | 0.30 | 0.00 | 0.07 | 0.78 | 0 [] |
| big-alns | 0.28 | 0.00 | 0.13 | 0.00 | 0 [] |
| fixed-alns | 0.27 | 0.00 | 0.10 | 0.50 | 0 [] |
| modular-menu-oracle | 0.28 | 0.00 | 0.06 | 0.77 | 0 [] |
| mono-menu-oracle | 0.30 | 0.00 | 0.05 | 0.35 | 0 [] |
| singles | 0.26 | 0.00 | 0.07 | 0.55 | 0 [] |
| splitmerge-greedy | 0.21 | 0.00 | 0.12 | 0.81 | 0 [] |
| splitmerge-rollout | 0.31 | 0.00 | 0.30 | 0.97 | 0 [] |
| ssi | 0.29 | 0.00 | 0.06 | 0.74 | 0 [] |

## F0onb / F0onb: 8 bases (144 missions)

commits ['29dc32c4']; settings ['{"connector": null, "exact_keys": true, "faults": "on", "p_dock": null, "t_dock": null}']

| method | n | mean frac | SD | tasks share | mean s | max s |
|---|---|---|---|---|---|---|
| alns-greedy | 144 | 0.6585 | 0.1073 | 0.742 | 253 | 1113 |
| splitmerge-rollout | 144 | 0.6530 | 0.1029 | 0.733 | 87 | 243 |
| fixed-alns | 144 | 0.6523 | 0.1003 | 0.712 | 112 | 634 |
| alns-ssi-frozen | 144 | 0.6397 | 0.1025 | 0.714 | 114 | 589 |
| modular-menu-oracle | 144 | 0.6362 | 0.0931 | 0.713 | 0 | 0 |
| ssi | 144 | 0.6256 | 0.0970 | 0.694 | 2 | 8 |
| splitmerge-greedy | 144 | 0.6042 | 0.0987 | 0.677 | 5 | 13 |
| singles | 144 | 0.4728 | 0.1085 | 0.608 | 1 | 2 |

| row | arm | comparator | n (planned) | Δ points | 95 % CI | SD | W/T/L | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| F1 | alns-greedy | ssi | 144 (–) | +3.29 | [+2.21, +4.30] | 6.41 | 104/2/38 | 0.0000 | (primary) |
| F1-fixed | alns-greedy | fixed-alns | 144 (–) | +0.62 | [-0.48, +1.67] | 6.78 | 83/1/60 | 0.2728 | (primary) |
| F1-fixed | alns-greedy | modular-menu-oracle | 144 (–) | +2.22 | [+1.25, +3.16] | 5.86 | 101/0/43 | 0.0000 | 0.0000 |
| F2 | alns-greedy | alns-ssi-frozen | 144 (–) | +1.88 | [+0.83, +2.86] | 6.24 | 93/2/49 | 0.0004 | (primary) |
| F3 | splitmerge-greedy | ssi | 144 (–) | -2.14 | [-3.09, -1.17] | 5.93 | 50/1/93 | 0.0000 | 0.0000 |
| F3 | splitmerge-rollout | splitmerge-greedy | 144 (–) | +4.89 | [+4.13, +5.64] | 4.72 | 127/1/16 | 0.0000 | 0.0000 |
| F3 | alns-greedy | splitmerge-rollout | 144 (–) | +0.54 | [-0.35, +1.39] | 5.42 | 84/1/59 | 0.2236 | 0.2236 |
| F3 | splitmerge-greedy | singles | 144 (–) | +13.14 | [+11.49, +14.85] | 10.38 | 128/0/16 | 0.0000 | 0.0000 |
| F3 | ssi | singles | 144 (–) | +15.28 | [+13.79, +16.78] | 9.08 | 137/2/5 | 0.0000 | 0.0000 |

Comparisons not in this group: alns-greedy vs menu-oracle; alns-greedy vs menu; alns-greedy vs itags; alns-greedy vs price-sm; reshape-ssi-known vs ssi; reshape-ssi-known vs menu-oracle; alns-greedy vs big-alns; alns-greedy vs mono-menu-oracle; alns-greedy-kit vs alns-ssi-frozen; alns-greedy vs alns-greedy-kit; splitmerge-greedy vs splitmerge-greedy-kit; splitmerge-greedy vs random-sm; random-sm vs singles; splitmerge-greedy-all vs splitmerge-greedy; alns-greedy-all vs alns-greedy

| method | faults | dock_aborts | shortfalls | broken | missing missions |
|---|---|---|---|---|---|
| alns-greedy | 0.26 | 0.00 | 0.22 | 0.97 | 0 [] |
| alns-ssi-frozen | 0.30 | 0.00 | 0.07 | 0.78 | 0 [] |
| fixed-alns | 0.31 | 0.00 | 0.09 | 0.50 | 0 [] |
| modular-menu-oracle | 0.28 | 0.00 | 0.06 | 0.77 | 0 [] |
| singles | 0.26 | 0.00 | 0.07 | 0.55 | 0 [] |
| splitmerge-greedy | 0.21 | 0.00 | 0.12 | 0.81 | 0 [] |
| splitmerge-rollout | 0.31 | 0.00 | 0.30 | 0.97 | 0 [] |
| ssi | 0.29 | 0.00 | 0.06 | 0.74 | 0 [] |

## F1: 8 bases (96 missions)

commits ['40959c1c']; settings ['{"connector": "f100_assumed", "exact_keys": true, "faults": "on", "p_dock": null, "t_dock": null, "world": "v2", "world_kw": "{}"}']

| method | n | mean frac | SD | tasks share | mean s | max s |
|---|---|---|---|---|---|---|
| reshape-ssi-known | 96 | 0.6804 | 0.0966 | 0.744 | 17 | 43 |
| alns-greedy | 96 | 0.6660 | 0.0994 | 0.727 | 792 | 4003 |
| menu-oracle | 96 | 0.6650 | 0.0905 | 0.715 | 239 | 790 |
| alns-greedy-kit | 96 | 0.6632 | 0.0987 | 0.724 | 310 | 1109 |
| splitmerge-rollout | 96 | 0.6513 | 0.1005 | 0.727 | 232 | 797 |
| alns-ssi-frozen | 96 | 0.6281 | 0.1028 | 0.711 | 79 | 536 |
| ssi | 96 | 0.6150 | 0.0959 | 0.691 | 2 | 7 |
| splitmerge-greedy-kit | 96 | 0.6106 | 0.0923 | 0.660 | 8 | 18 |
| splitmerge-greedy | 96 | 0.6069 | 0.0960 | 0.657 | 14 | 30 |
| menu | 96 | 0.6032 | 0.0930 | 0.702 | 2 | 7 |
| price-sm | 96 | 0.5968 | 0.1146 | 0.657 | 29 | 68 |
| itags | 96 | 0.5864 | 0.0935 | 0.678 | 7 | 42 |
| random-sm | 96 | 0.4898 | 0.0970 | 0.630 | 9 | 22 |
| singles | 96 | 0.4605 | 0.1046 | 0.600 | 1 | 2 |

| row | arm | comparator | n (planned) | Δ points | 95 % CI | SD | W/T/L | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| F1 | alns-greedy | ssi | 96 (–) | +5.11 | [+3.79, +6.44] | 6.73 | 76/0/20 | 0.0000 | (primary) |
| F1 | alns-greedy | menu-oracle | 96 (–) | +0.10 | [-1.03, +1.23] | 5.68 | 47/1/48 | 0.8564 | 1.0000 |
| F1 | alns-greedy | menu | 96 (–) | +6.28 | [+4.87, +7.66] | 7.11 | 78/0/18 | 0.0000 | 0.0000 |
| F1 | alns-greedy | itags | 96 (–) | +7.96 | [+6.59, +9.31] | 6.83 | 85/0/11 | 0.0000 | 0.0000 |
| F1 | alns-greedy | price-sm | 96 (–) | +6.92 | [+5.58, +8.38] | 7.08 | 88/0/8 | 0.0000 | 0.0000 |
| F1 | reshape-ssi-known | ssi | 96 (–) | +6.55 | [+5.54, +7.60] | 5.19 | 90/1/5 | 0.0000 | 0.0000 |
| F1 | reshape-ssi-known | menu-oracle | 96 (–) | +1.55 | [+0.77, +2.33] | 3.87 | 57/1/38 | 0.0004 | 0.0028 |
| F2 | alns-greedy | alns-ssi-frozen | 96 (–) | +3.79 | [+2.46, +5.10] | 6.64 | 73/1/22 | 0.0000 | (primary) |
| F2b | alns-greedy-kit | alns-ssi-frozen | 96 (–) | +3.51 | [+2.17, +4.86] | 6.81 | 71/1/24 | 0.0000 | 0.0000 |
| F2b | alns-greedy | alns-greedy-kit | 96 (–) | +0.28 | [-0.85, +1.42] | 5.73 | 49/2/45 | 0.6212 | 1.0000 |
| F2b | splitmerge-greedy | splitmerge-greedy-kit | 96 (–) | -0.38 | [-1.48, +0.77] | 5.71 | 38/2/56 | 0.5120 | 1.0000 |
| F3 | splitmerge-greedy | ssi | 96 (–) | -0.81 | [-2.03, +0.41] | 6.11 | 43/0/53 | 0.1904 | 0.7616 |
| F3 | splitmerge-rollout | splitmerge-greedy | 96 (–) | +4.44 | [+3.45, +5.46] | 5.02 | 78/2/16 | 0.0000 | 0.0000 |
| F3 | alns-greedy | splitmerge-rollout | 96 (–) | +1.48 | [+0.47, +2.42] | 4.88 | 65/0/31 | 0.0046 | 0.0230 |
| F3 | splitmerge-greedy | random-sm | 96 (–) | +11.71 | [+10.51, +12.93] | 6.09 | 95/0/1 | 0.0000 | 0.0000 |
| F3 | splitmerge-greedy | singles | 96 (–) | +14.64 | [+12.70, +16.62] | 9.84 | 88/0/8 | 0.0000 | 0.0000 |
| F3 | random-sm | singles | 96 (–) | +2.93 | [+1.18, +4.72] | 8.86 | 59/1/36 | 0.0008 | 0.0048 |
| F3 | ssi | singles | 96 (–) | +15.45 | [+13.69, +17.25] | 8.98 | 93/0/3 | 0.0000 | 0.0000 |

Equivalence reshape-ssi-known vs alns-greedy (margin ±2.0 points): 90 % CI [+0.52, +2.40] → not shown equivalent (n=96)

Comparisons not in this group: alns-greedy vs fixed-alns; alns-greedy vs big-alns; alns-greedy vs mono-menu-oracle; alns-greedy vs modular-menu-oracle; splitmerge-greedy-all vs splitmerge-greedy; alns-greedy-all vs alns-greedy

Regime map: mean value share per task family

| method | crate | drag | grasp | inspect | litter | pallet | reach | tote | tow |
|---|---|---|---|---|---|---|---|---|---|
| alns-greedy | 0.490 | 0.275 | 0.816 | 0.753 | 0.289 | 0.915 | 0.641 | 0.895 | 0.435 |
| alns-greedy-kit | 0.474 | 0.432 | 0.672 | 0.514 | 0.193 | 0.941 | 0.779 | 0.930 | 0.514 |
| alns-ssi-frozen | 0.409 | 0.319 | 0.696 | 0.767 | 0.000 | 0.960 | 0.721 | 0.891 | 0.436 |
| itags | 0.436 | 0.151 | 0.672 | 0.767 | 0.000 | 0.950 | 0.481 | 0.893 | 0.280 |
| menu | 0.423 | 0.225 | 0.705 | 0.797 | 0.000 | 0.917 | 0.601 | 0.896 | 0.327 |
| menu-oracle | 0.442 | 0.317 | 0.747 | 0.635 | 0.142 | 0.988 | 0.700 | 0.911 | 0.454 |
| price-sm | 0.466 | 0.157 | 0.751 | 0.705 | 0.230 | 0.909 | 0.609 | 0.791 | 0.275 |
| random-sm | 0.396 | 0.127 | 0.711 | 0.617 | 0.000 | 0.425 | 0.578 | 0.856 | 0.177 |
| reshape-ssi-known | 0.450 | 0.341 | 0.702 | 0.770 | 0.228 | 0.969 | 0.730 | 0.914 | 0.494 |
| singles | 0.397 | 0.115 | 0.470 | 0.541 | 0.000 | 0.000 | 0.741 | 0.966 | 0.164 |
| splitmerge-greedy | 0.500 | 0.219 | 0.764 | 0.702 | 0.177 | 0.931 | 0.573 | 0.794 | 0.398 |
| splitmerge-greedy-kit | 0.438 | 0.346 | 0.648 | 0.521 | 0.183 | 0.947 | 0.652 | 0.839 | 0.418 |
| splitmerge-rollout | 0.499 | 0.360 | 0.798 | 0.751 | 0.274 | 0.954 | 0.622 | 0.815 | 0.492 |
| ssi | 0.412 | 0.279 | 0.657 | 0.748 | 0.000 | 0.970 | 0.664 | 0.874 | 0.414 |
| Δ alns-greedy − ssi (points) | +7.8 [+2.5, +13.7] | -0.4 [-6.9, +6.6] | +15.9 [+10.5, +21.4] | +0.5 [-4.7, +5.7] | +28.9 [+21.5, +36.6] | -5.4 [-9.8, -1.2] | -2.3 [-7.0, +2.5] | +2.2 [+0.1, +4.2] | +2.2 [-3.0, +7.5] |
| Δ alns-greedy − menu-oracle (points) | +4.8 [-0.3, +10.5] | -4.2 [-10.3, +2.0] | +6.8 [+2.8, +11.2] | +11.8 [+5.0, +19.0] | +14.7 [+7.4, +22.5] | -7.2 [-11.3, -3.9] | -5.9 [-11.4, -0.2] | -1.6 [-3.4, +0.2] | -1.8 [-7.7, +4.4] |
| Δ alns-greedy − alns-ssi-frozen (points) | +8.1 [+3.0, +13.9] | -4.4 [-10.4, +1.6] | +12.0 [+7.9, +16.6] | -1.4 [-6.7, +3.6] | +28.9 [+21.5, +36.6] | -4.5 [-9.0, -0.2] | -8.0 [-12.6, -3.3] | +0.5 [-1.4, +2.2] | -0.1 [-5.0, +4.6] |

| method | faults | dock_aborts | shortfalls | broken | missing missions |
|---|---|---|---|---|---|
| alns-greedy | 0.26 | 0.00 | 0.23 | 0.85 | 0 [] |
| alns-greedy-kit | 0.25 | 0.00 | 0.25 | 0.82 | 0 [] |
| alns-ssi-frozen | 0.25 | 0.00 | 0.08 | 0.85 | 0 [] |
| itags | 0.26 | 0.00 | 0.03 | 0.81 | 0 [] |
| menu | 0.20 | 0.00 | 0.05 | 0.75 | 0 [] |
| menu-oracle | 0.29 | 0.00 | 0.05 | 0.77 | 0 [] |
| price-sm | 0.12 | 0.00 | 0.08 | 0.75 | 0 [] |
| random-sm | 0.24 | 0.00 | 0.12 | 0.77 | 0 [] |
| reshape-ssi-known | 0.26 | 0.00 | 0.21 | 0.88 | 0 [] |
| singles | 0.27 | 0.00 | 0.04 | 0.55 | 0 [] |
| splitmerge-greedy | 0.12 | 0.00 | 0.14 | 0.71 | 0 [] |
| splitmerge-greedy-kit | 0.24 | 0.00 | 0.15 | 0.79 | 0 [] |
| splitmerge-rollout | 0.31 | 0.00 | 0.31 | 0.98 | 0 [] |
| ssi | 0.20 | 0.00 | 0.08 | 0.83 | 0 [] |

