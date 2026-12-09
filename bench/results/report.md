# Benchmark: base vs final

Simulated sessions, seeds [11, 12, 13]; mean ± sd over seeds. Metrics: bench/METRICS.md.

## mono

| metric | base | final |
|---|---|---|
| M1_eta_snr.L | 0.8688 ± 0.049 | 0.9272 ± 0.013 |
| M2_bg_block_rms_sigma.L | 0.1269 ± 0.0079 | 0.116 ± 0.0073 |
| M2_blank_sky_offset_sigma.L | -0.1899 ± 0.012 | -0.0256 ± 0.0048 |
| M2_lsb_bias_pct.L | -8.3 ± 2.2 | 2.363 ± 2.5 |
| M3_science.chi2_nu | 1.147 ± 0.15 | 1.247 ± 0.13 |
| M3_science.ellipticity | 0.07233 ± 0.02 | 0.0737 ± 0.021 |
| M3_science.flux_change_pct.L | 4.125 ± 0.86 | 3.867 ± 0.78 |
| M3_science.fwhm_coadd_px | 3.732 ± 0.23 | 3.732 ± 0.23 |
| M3_science.fwhm_science_px | 2.605 ± 0.047 | 2.6 ± 0.043 |
| M3_science.lsb_bias_pct.L | -11.43 ± 1.8 | -0.5533 ± 2.2 |
| M3_science.n_bright | 5 ± 1.6 | 5 ± 1.6 |
| M3_science.trough_over_3sigma_bright_frac | 0 ± 0 | 0 ± 0 |
| M3_science.trough_sigma_bright_median | 0.1967 ± 0.28 | 0.2567 ± 0.36 |
| M4_astrometric_rms_raw_px | 0.0422 ± 0.0069 | 0.04227 ± 0.0068 |
| M6_noise_whiteness.L.box_var_ratio.4 | 1.124 ± 0.071 | 1.045 ± 0.065 |
| M6_noise_whiteness.L.box_var_ratio.8 | 1.458 ± 0.15 | 1.281 ± 0.17 |
| M6_noise_whiteness.L.lag1_x | 0.01167 ± 0.00095 | 0.0093 ± 0.00042 |
| M6_noise_whiteness.L.lag1_y | 0.01247 ± 0.0018 | 0.0098 ± 0.0016 |
| M6_noise_whiteness.L.z_std | 0.9523 ± 0.0049 | 0.9967 ± 0.0073 |
| coadd.fwhm_px | 3.772 ± 0.22 | 3.772 ± 0.22 |
| coadd.fwhm_raw_px | 3.772 ± 0.22 | 3.772 ± 0.22 |
| coadd.n_phot_stars | 35.67 ± 6.5 | 35.67 ± 6.5 |
| frames_accepted.L | 24 ± 0 | 24 ± 0 |
| run.peak_rss_mib | 704.8 ± 16 | 392.3 ± 8.7 |
| run.wall_s | 8.4 ± 0.5 | 7.75 ± 0.63 |
| wall_time_s | 7.5 ± 0.54 | 6.9 ± 0.57 |

## osc

| metric | base | final |
|---|---|---|
| M1_eta_snr.B | 0.8984 ± 0.068 | 0.8792 ± 0.035 |
| M1_eta_snr.G | 0.8749 ± 0.032 | 0.8223 ± 0.012 |
| M1_eta_snr.R | 0.8395 ± 0.061 | 0.8039 ± 0.028 |
| M2_bg_block_rms_sigma.B | 0.1136 ± 0.011 | 0.1354 ± 0.02 |
| M2_bg_block_rms_sigma.G | 0.1222 ± 0.0094 | 0.144 ± 0.011 |
| M2_bg_block_rms_sigma.R | 0.1168 ± 0.004 | 0.1369 ± 0.0097 |
| M2_blank_sky_offset_sigma.B | -0.1708 ± 0.035 | -0.0655 ± 0.019 |
| M2_blank_sky_offset_sigma.G | -0.2097 ± 0.039 | -0.05667 ± 0.026 |
| M2_blank_sky_offset_sigma.R | -0.169 ± 0.037 | -0.07923 ± 0.017 |
| M2_lsb_bias_pct.B | -5.177 ± 2.7 | -1.08 ± 2.8 |
| M2_lsb_bias_pct.G | -8.18 ± 4 | -0.75 ± 3.5 |
| M2_lsb_bias_pct.R | -4.123 ± 3 | -0.4633 ± 0.71 |
| M3_science.chi2_nu | 1.372 ± 0.24 | 1.523 ± 0.22 |
| M3_science.ellipticity | 0.04957 ± 0.039 | 0.0508 ± 0.038 |
| M3_science.flux_change_pct.B | 2.467 ± 2 | 3.932 ± 2.8 |
| M3_science.flux_change_pct.G | 3.475 ± 0.91 | 5.225 ± 2.5 |
| M3_science.flux_change_pct.R | 2.124 ± 2.4 | 0.8863 ± 5 |
| M3_science.fwhm_coadd_px | 3.78 ± 0.082 | 3.78 ± 0.082 |
| M3_science.fwhm_science_px | 2.926 ± 0.094 | 2.926 ± 0.094 |
| M3_science.lsb_bias_pct.B | 1.703 ± 2.3 | -2.983 ± 4 |
| M3_science.lsb_bias_pct.G | 7.007 ± 3 | -3.787 ± 4.6 |
| M3_science.lsb_bias_pct.R | -24.87 ± 3.6 | -5.897 ± 2 |
| M3_science.n_bright | 4.333 ± 1.2 | 4.333 ± 1.2 |
| M3_science.trough_over_3sigma_bright_frac | 0 ± 0 | 0 ± 0 |
| M3_science.trough_sigma_bright_median | 0.1033 ± 0.15 | 0.1267 ± 0.18 |
| M4_astrometric_rms_raw_px | 0.07397 ± 0.024 | 0.074 ± 0.024 |
| M5_channel_scale_err_pct.B/G | -0.9633 ± 0.34 | -1.187 ± 0.49 |
| M5_channel_scale_err_pct.R/G | -0.38 ± 0.14 | -0.3267 ± 0.17 |
| M5_star_colour_err_pct | 1.227 ± 0.38 | 1.128 ± 0.29 |
| M6_noise_whiteness.B.box_var_ratio.4 | 1.071 ± 0.028 | 1.111 ± 0.044 |
| M6_noise_whiteness.B.box_var_ratio.8 | 1.102 ± 0.044 | 1.122 ± 0.11 |
| M6_noise_whiteness.B.lag1_x | 0.007633 ± 0.0081 | 0.0095 ± 0.0098 |
| M6_noise_whiteness.B.lag1_y | -0.002033 ± 0.0017 | 0.0005333 ± 0.0025 |
| M6_noise_whiteness.B.z_std | 0.925 ± 0.0073 | 0.995 ± 0.0065 |
| M6_noise_whiteness.G.box_var_ratio.4 | 1.09 ± 0.036 | 1.122 ± 0.0082 |
| M6_noise_whiteness.G.box_var_ratio.8 | 1.566 ± 0.49 | 1.389 ± 0.34 |
| M6_noise_whiteness.G.lag1_x | 0.006333 ± 0.0059 | 0.006633 ± 0.0076 |
| M6_noise_whiteness.G.lag1_y | -0.0003 ± 0.0079 | 6.667e-05 ± 0.01 |
| M6_noise_whiteness.G.z_std | 0.9047 ± 0.013 | 0.988 ± 0.0096 |
| M6_noise_whiteness.R.box_var_ratio.4 | 1.032 ± 0.025 | 1.037 ± 0.087 |
| M6_noise_whiteness.R.box_var_ratio.8 | 1.337 ± 0.067 | 1.502 ± 0.17 |
| M6_noise_whiteness.R.lag1_x | -0.01183 ± 0.031 | -0.01073 ± 0.029 |
| M6_noise_whiteness.R.lag1_y | 0.01133 ± 0.024 | 0.01593 ± 0.026 |
| M6_noise_whiteness.R.z_std | 0.947 ± 0.0065 | 1.001 ± 0.034 |
| coadd.fwhm_px | 3.802 ± 0.065 | 3.802 ± 0.065 |
| coadd.fwhm_raw_px | 3.802 ± 0.065 | 3.802 ± 0.065 |
| coadd.n_phot_stars | 33 ± 4.5 | 33 ± 4.5 |
| display_stars.bright.colour_err_core_pct | 0.72 ± 0.49 | 0.7367 ± 0.42 |
| display_stars.bright.colour_err_ring_pct | 0.58 ± 0.093 | 0.7233 ± 0.11 |
| display_stars.bright.dark_ring_permille_max | 3.087 ± 2.4 | 4.887 ± 5.4 |
| display_stars.bright.dark_ring_permille_median | 0.1133 ± 0.16 | 0 ± 0 |
| display_stars.bright.n | 7 ± 2.9 | 7 ± 2.9 |
| frames_accepted.OSC | 64 ± 0 | 64 ± 0 |
| run.peak_rss_mib | 2288 ± 97 | 1127 ± 54 |
| run.wall_s | 20.37 ± 1.4 | 15.2 ± 1.5 |
| wall_time_s | 19.5 ± 1.4 | 14.33 ± 1.5 |

## osc_bright

| metric | base | final |
|---|---|---|
| M1_eta_snr.B | 0.7654 ± 0.12 | 0.8036 ± 0.14 |
| M1_eta_snr.G | 0.836 ± 0.069 | 0.8196 ± 0.015 |
| M1_eta_snr.R | 0.7958 ± 0.023 | 0.934 ± 0.018 |
| M2_bg_block_rms_sigma.B | 0.122 ± 0.0018 | 0.1272 ± 0.0098 |
| M2_bg_block_rms_sigma.G | 0.1256 ± 0.0087 | 0.1385 ± 0.0049 |
| M2_bg_block_rms_sigma.R | 0.1439 ± 0.018 | 0.143 ± 0.018 |
| M2_blank_sky_offset_sigma.B | -0.1618 ± 0.031 | -0.07945 ± 0.0013 |
| M2_blank_sky_offset_sigma.G | -0.1752 ± 0.03 | -0.05225 ± 0.011 |
| M2_blank_sky_offset_sigma.R | -0.1438 ± 0.022 | -0.07175 ± 0.00085 |
| M2_lsb_bias_pct.B | -4.935 ± 2 | 0.315 ± 0.41 |
| M2_lsb_bias_pct.G | -7.03 ± 0.11 | -0.785 ± 2.7 |
| M2_lsb_bias_pct.R | -4.68 ± 1.9 | -0.4 ± 0.17 |
| M3_science.chi2_nu | 1.848 ± 0.24 | 2.11 ± 0.23 |
| M3_science.ellipticity | 0.1086 ± 0.0016 | 0.05995 ± 0.033 |
| M3_science.flux_change_pct.B | 1.8 ± 1.7 | 1.67 ± 0 |
| M3_science.flux_change_pct.G | 4.337 ± 0.77 | 5.002 ± 1.8 |
| M3_science.flux_change_pct.R | 5.056 ± 3.1 | 8.684 ± 0 |
| M3_science.fwhm_coadd_px | 3.752 ± 0.075 | 3.758 ± 0.08 |
| M3_science.fwhm_science_px | 2.946 ± 0.2 | 2.926 ± 0.18 |
| M3_science.lsb_bias_pct.B | 0.14 ± 0.96 | -3.005 ± 0.29 |
| M3_science.lsb_bias_pct.G | 6.935 ± 1.3 | -4.605 ± 1.2 |
| M3_science.lsb_bias_pct.R | -27.33 ± 2.9 | -8.47 ± 1.9 |
| M3_science.n_bright | 4 ± 0 | 4 ± 0 |
| M3_science.n_saturated | 10 ± 1 | 10 ± 1 |
| M3_science.trough_over_3sigma_bright_frac | 0.25 ± 0.25 | 0.25 ± 0.25 |
| M3_science.trough_over_3sigma_saturated_frac | 0.091 ± 0.091 | 0.091 ± 0.091 |
| M3_science.trough_sigma_bright_median | 1.24 ± 1.2 | 1.13 ± 1.1 |
| M3_science.trough_sigma_saturated_median | 0 ± 0 | 0 ± 0 |
| M4_astrometric_rms_raw_px | 0.0655 ± 0.0032 | 0.06655 ± 0.0023 |
| M5_channel_scale_err_pct.B/G | -1.105 ± 1.1 | -0.98 ± 1.4 |
| M5_channel_scale_err_pct.R/G | -0.485 ± 0.3 | -0.735 ± 0.77 |
| M5_saturated_halo_colour_err_pct | 4.391 ± 0.64 | 4.299 ± 0.44 |
| M5_star_colour_err_pct | 1.399 ± 0.12 | 1.761 ± 0.029 |
| M6_noise_whiteness.B.box_var_ratio.4 | 1.095 ± 0.034 | 1.073 ± 0.028 |
| M6_noise_whiteness.B.box_var_ratio.8 | 1.539 ± 0.24 | 1.319 ± 0.3 |
| M6_noise_whiteness.B.lag1_x | 0.0109 ± 0.0012 | 0.0085 ± 0.0009 |
| M6_noise_whiteness.B.lag1_y | 0.0032 ± 0.0002 | 0.0006 ± 0.0054 |
| M6_noise_whiteness.B.z_std | 0.9015 ± 0.0055 | 0.9995 ± 0.013 |
| M6_noise_whiteness.G.box_var_ratio.4 | 1.069 ± 0.11 | 1.079 ± 0.026 |
| M6_noise_whiteness.G.box_var_ratio.8 | 1.175 ± 0.087 | 1.019 ± 0.0095 |
| M6_noise_whiteness.G.lag1_x | -0.00145 ± 0.0023 | -0.0018 ± 0.0087 |
| M6_noise_whiteness.G.lag1_y | 0.0056 ± 0.0018 | 0.007 ± 0.0087 |
| M6_noise_whiteness.G.z_std | 0.892 ± 0.002 | 1.003 ± 0.0005 |
| M6_noise_whiteness.R.box_var_ratio.4 | 1.063 ± 0.094 | 1.038 ± 0.079 |
| M6_noise_whiteness.R.box_var_ratio.8 | 1.238 ± 0.19 | 1.248 ± 0.1 |
| M6_noise_whiteness.R.lag1_x | 0.0158 ± 0.0019 | 0.0129 ± 0.0007 |
| M6_noise_whiteness.R.lag1_y | -0.00385 ± 0.011 | -0.00615 ± 0.0069 |
| M6_noise_whiteness.R.z_std | 0.926 ± 0.003 | 0.9975 ± 0.0005 |
| coadd.fwhm_px | 3.837 ± 0.01 | 3.842 ± 0.005 |
| coadd.fwhm_raw_px | 3.837 ± 0.01 | 3.842 ± 0.005 |
| coadd.n_phot_stars | 27.5 ± 0.5 | 26 ± 2 |
| display_stars.bright.colour_err_core_pct | 0.505 ± 0.23 | 0.365 ± 0.11 |
| display_stars.bright.colour_err_ring_pct | 1.095 ± 0.39 | 1.035 ± 0.67 |
| display_stars.bright.dark_ring_permille_max | 10.65 ± 0.37 | 9.09 ± 1.4 |
| display_stars.bright.dark_ring_permille_median | 0.64 ± 0.15 | 0.33 ± 0.26 |
| display_stars.bright.n | 6.5 ± 0.5 | 6.5 ± 0.5 |
| display_stars.saturated.colour_err_core_pct | 8.165 ± 0.25 | 8.17 ± 0.17 |
| display_stars.saturated.colour_err_ring_pct | 1.465 ± 0.97 | 1.83 ± 1.2 |
| display_stars.saturated.dark_ring_permille_max | 15.32 ± 15 | 15.76 ± 16 |
| display_stars.saturated.dark_ring_permille_median | 0 ± 0 | 0 ± 0 |
| display_stars.saturated.n | 10 ± 1 | 10 ± 1 |
| frames_accepted.OSC | 64 ± 0 | 64 ± 0 |
| run.peak_rss_mib | 2335 ± 26 | 1113 ± 61 |
| run.wall_s | 17.34 ± 1.2 | 14.09 ± 0.62 |
| wall_time_s | 17.3 ± 0.4 | 13.45 ± 0.75 |

## Reproducibility

- base: coadd bytes identical on a rerun: True
- final: coadd bytes identical on a rerun: True
