# South-African-Underwater Vessel Noise Algorithmic Pipeline

<p><img width="1920" height="898" alt="Screenshot 2026-12-10 at 22-27-00" src="https://github.com/user-attachments/assets/9adc01dc-002f-47d8-97c3-0070180c0237" />
</p>
<p>How much of the sound at South African coastal stations looks like an added vessel? A one-minute, third-octave study with synthetic mixtures, a simple energy baseline and relative maps </p>

<h1>ABSTRACT</h1>

<p>We estimate the share of received acoustic energy contributed by an added vessel passage in 15-minute windows of one-minute third-octave levels (25 bands, 31.6 Hz to 7.94 kHz). Because the 1.7 million South African records are unlabelled, a residual convolutional network was trained on controlled energy-domain mixtures of real South African backgrounds and external vessel clips from Ocean Networks Canada, with backgrounds split by station and week and vessel clips split by vessel. On held-out synthetic mixtures with unseen vessels the model scores 0.951 (1 − RMSE) against 0.770 for a received-energy baseline and 0.762 for a constant. That result did not transfer: the same model scored 0.678 on the public leaderboard, and only a post-hoc rescaling fitted to leaderboard feedback lifted it to 0.815. Diagnostics show that the test additions are not reproduced by the ONC or HearMyShip clips we hold. On 18 real windows the model separates windows with added-like spectral structure from controls where the energy baseline does not, but no independent vessel record was available, so we make no attribution claims. Maps report a relative, unitless proxy that is below 0.4 % at every station.</p>

<img width="1780" height="877" alt="train_curves" src="https://github.com/user-attachments/assets/83be0242-487c-48ae-ad92-9c96a8bf57a8" />
<img width="1380" height="777" alt="eval_tolerance" src="https://github.com/user-attachments/assets/e749eb4d-15ad-4d7c-9755-23975aeece9f" />

<img width="1980" height="777" alt="eval_leave_station_out" src="https://github.com/user-attachments/assets/8af44e71-cc05-42fb-9ce7-8a6423f28f7b" />

<img width="1180" height="977" alt="eval_roc" src="https://github.com/user-attachments/assets/65cec765-b501-4619-8774-6461815e12d1" />
<img width="1980" height="777" alt="eval_leave_station_out" src="https://github.com/user-attachments/assets/e67eae60-e286-4dcb-93b9-4a01922a0b78" />
<img width="2180" height="778" alt="eda_target_and_splits" src="https://github.com/user-attachments/assets/244a2897-30bb-47c5-a10d-ea5a06861274" />
<img width="1977" height="1170" alt="eda_station_spectra" src="https://github.com/user-attachments/assets/57b4a095-a6ab-425b-a32f-995545bea94c" />
<img width="2032" height="777" alt="eda_monthly" src="https://github.com/user-attachments/assets/1b815445-5d38-4070-a06d-beefae48f940" />
<img width="2324" height="977" alt="eda_embeddings" src="https://github.com/user-attachments/assets/7ad29021-d00b-449a-9600-d4d82263ccf7" />
<img width="1777" height="970" alt="eda_domain_comparison" src="https://github.com/user-attachments/assets/a16f629f-f63b-43cd-b05c-12550bcfe6b4" />


