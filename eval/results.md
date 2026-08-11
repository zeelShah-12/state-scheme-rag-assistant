# Retrieval Eval Results

- Retrieval hit rate: **25/25** (100%) -- did the expected scheme actually appear in citations
- Grounding (no hallucinated citations on out-of-domain questions): **1/1**
- Average latency: 54ms across 26 questions

| # | Question | Expected | Cited | Pass | Latency |
|---|----------|----------|-------|------|---------|
| 1 | What is the age eligibility for the Old Age Pension schem... | old_age_pension | old_age_pension | PASS | 93ms |
| 2 | What benefits does the Chiranjeevi Yojana provide? | chiranjeevi | chiranjeevi | PASS | 31ms |
| 3 | How much money does a girl get under Mukhyamantri Rajshri... | rajshri | rajshri | PASS | 47ms |
| 4 | What is the Devnarayan Yojana for? | devnarayan | devnarayan | PASS | 46ms |
| 5 | Who is eligible for the Yuva Sambal unemployment allowance? | yuva_sambal | yuva_sambal | PASS | 47ms |
| 6 | What does the Diggi farm pond subsidy scheme cover? | diggi_anudan_yojana | diggi_anudan_yojana | PASS | 47ms |
| 7 | What is the Rajasthan MSME Policy 2024 about? | rajasthan_msme_policy_2024 | rajasthan_msme_policy_2024 | PASS | 47ms |
| 8 | What support does Indira Mahila Shakti Udyam Protsahan Yo... | indira_mahila_shakti_udyam_protsahan_yojana | indira_mahila_shakti_udyam_protsahan_yojana | PASS | 46ms |
| 9 | What scholarship does Rajiv Gandhi Scholarship for Academ... | rajiv_gandhi_scholarship_academic_excellence | mcm_scholarship_sebc, merit_cum_means_scholarship_gj, rajiv_gandhi_scholarship_academic_excellence | PASS | 61ms |
| 10 | मुख्यमंत्री राजश्री योजना के तहत कितनी राशि मिलती है? | rajshri | rajshri | PASS | 47ms |
| 11 | वृद्धावस्था पेंशन योजना के लिए आयु पात्रता क्या है? | old_age_pension | old_age_pension, social_security_pension_mp | PASS | 47ms |
| 12 | What benefits does Mukhyamantri Amrutam Yojana provide in... | ma_yojana | ma_yojana | PASS | 30ms |
| 13 | What is the Vahli Dikri Yojana for girls in Gujarat? | vahli_dikri_yojana | vahli_dikri_yojana | PASS | 47ms |
| 14 | Who qualifies for Niradhar Vrudh Sahay Yojana old age pen... | niradhar_vrudh_sahay_yojana | mukhyamantri_kisan_sahay_yojana, niradhar_vrudh_sahay_yojana | PASS | 63ms |
| 15 | What does the Palak Mata-Pita Yojana provide for foster p... | palak_mata_pita_yojana | palak_mata_pita_yojana | PASS | 46ms |
| 16 | What support does Mukhyamantri Kisan Sahay Yojana give fa... | mukhyamantri_kisan_sahay_yojana | mukhyamantri_kisan_sahay_yojana, niradhar_vrudh_sahay_yojana | PASS | 78ms |
| 17 | What is the Student Start-up and Innovation Policy SSIP a... | ssip_startup_policy | mp_startup_policy_2022, ssip_startup_policy | PASS | 125ms |
| 18 | What benefits does Deendayal Disabled Rehabilitation Sche... | ddrs_disability_rehabilitation | ddrs_disability_rehabilitation | PASS | 77ms |
| 19 | What does Ayushman Bharat Niramayam Yojana cover in Madhy... | ayushman_bharat_mp_niramayam | ayushman_bharat_mp_niramayam | PASS | 47ms |
| 20 | How much money does Mukhyamantri Ladli Laxmi Yojana give ... | ladli_laxmi_yojana_mp | ladli_laxmi_yojana_mp | PASS | 46ms |
| 21 | What is the Jai Kisan Fasal Rin Mafi crop loan waiver sch... | mp_karj_mafi_yojana | mp_karj_mafi_yojana | PASS | 47ms |
| 22 | What does the Mukhyamantri Jan Kalyan Shiksha Protsahan Y... | mp_mmjky_college_scholarship | mcm_scholarship_sebc, merit_cum_means_scholarship_gj, mp_mmjky_college_scholarship | PASS | 63ms |
| 23 | What is Samajik Suraksha Pension Yojana for elderly peopl... | social_security_pension_mp | social_security_pension_mp | PASS | 46ms |
| 24 | What benefits does Indira Gandhi National Disability Pens... | mp_igndps_disability_pension | mp_igndps_disability_pension | PASS | 61ms |
| 25 | What documents are required for Palanhar Yojana application? | palanhar | palanhar | PASS | 47ms |
| 26 | What is the capital of France? | *(none)* | *(none)* | PASS | 47ms |