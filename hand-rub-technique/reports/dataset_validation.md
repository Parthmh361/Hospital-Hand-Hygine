# Dataset validation

Videos validated: 1123. Frame counts are ACTUALLY DECODED.
Not yet available: none.

## Findings (ranked)

- **BLOCKER** PSKUS department 'Reanimācija' (designated test) has 0 extracted labelled videos yet (DataSets not extracted): 0 (e.g. -)
- **WARNING** jurmala: annotation files without a video: 1 (e.g. Location_2/Annotator_2/2021-06-07_13-12-44_camera100.avi-fix.json)
- **WARNING** split 'val' has 0 s of class 'other' (non-rubbing): the held-out set cannot measure false alarms: 0 (e.g. -)
- **WARNING** split 'test' has 0 s of class 'other' (non-rubbing): the held-out set cannot measure false alarms: 0 (e.g. -)
- **WARNING** PSKUS department '32.intensīvā' (designated val) has 0 extracted labelled videos yet (DataSets not extracted): 0 (e.g. -)
- **WARNING** handwash.sources.metc_participant mis-parses names with a '+' in the participant field (e.g. '...-64+-2' -> participant 6, val) so participant 64 leaks across train/val: 1 (e.g. 2021-08-12_13-29-59-64+-2.mp4->metc6/val)
- **WARNING** duplicate file (identical bytes) within one split ['train']: 2 (e.g. metc_Interface_number_1_2021-06-30_10-28-33-2-1+labots, metc_Interface_number_1_2021-06-30_10-28-33-2-1_labots)
- **WARNING** duplicate file (identical bytes) within one split ['train']: 2 (e.g. kaggle_HandWash_002_A_12_G_01, kaggle_HandWash_004_A_12_G_01)
- **WARNING** duplicate file (identical bytes) within one split ['train']: 2 (e.g. kaggle_HandWash_003_A_11_G_01, kaggle_HandWash_005_A_11_G_01)
- **WARNING** duplicate file (identical bytes) within one split ['train']: 2 (e.g. kaggle_HandWash_003_A_12_G_01, kaggle_HandWash_005_A_12_G_01)
- **WARNING** duplicate file (identical bytes) within one split ['val']: 2 (e.g. kaggle_HandWash_010_A_11_G_02, kaggle_HandWash_011_A_11_G_02)
- **WARNING** duplicate file (identical bytes) within one split ['test']: 2 (e.g. kaggle_HandWash_012_A_12_G_03, kaggle_HandWash_014_A_12_G_03)
- **WARNING** duplicate file (identical bytes) within one split ['train']: 2 (e.g. kaggle_HandWash_001_A_01_G01, kaggle_HandWash_005_A_01_G01)
- **WARNING** duplicate file (identical bytes) within one split ['train']: 2 (e.g. kaggle_HandWash_002_A_04_G_01, kaggle_HandWash_008_A_04_G_01)
- **WARNING** duplicate file (identical bytes) within one split ['train']: 2 (e.g. kaggle_HandWash_004_A_07_G_01, kaggle_HandWash_005_A_07_G_01)
- **WARNING** duplicate file (identical bytes) within one split ['test']: 2 (e.g. kaggle_HandWash_012_A_10_G_03, kaggle_HandWash_014_A_10_G_03)
- **INFO** kaggle: mixed resolutions {'720x480': 204, '1920x1080': 96} (all other sources are 320x240 or 640x480): 300 (e.g. -)

## Per source

### pskus
- videos 606, hours 6.66, resolutions {'320x240': 606}, fps {30.0: 606}
- labels: {'annotation_files': 1255, 'parse_errors': 0, 'length_mismatch': 0, 'length_diff_hist': {}, 'bad_codes': 0, 'csv_json_inconsistent': 0, 'csv_checked': 1255, 'videos_all_annotators_dropped': [], 'videos_some_annotators_dropped': 0, 'frames_are_decoded': True}
- agreement (467 multi-annotator videos): exact 0.856 on frames all annotators mark washing; is_washing agreement 0.922 (kappa 0.794); kappa 8-class all frames pooled 0.801, washing frames pooled 0.795; pair-macro 0.794 / 0.788; Fleiss {'4': 0.7872035636764483, '3': 0.6659572208162403}
- strict majority kept 569972 of 611050 frames; lost to +-15 frame margin 93525 (kept 476447)
- training-label seconds (consensus, ours8): {'other': 7022.0, 'palm to palm': 884.4, 'back of hands': 1000.0, 'between fingers': 513.2, 'backs of fingers': 679.8, 'thumbs': 538.2, 'fingertips': 528.8, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 9394.8, 'ignored (no consensus / margin)': 3418.6}

### jurmala
- videos 5, hours 0.02, resolutions {'640x480': 5}, fps {30.0: 5}
- labels: {'annotation_files': 9, 'parse_errors': 0, 'length_mismatch': 0, 'length_diff_hist': {}, 'bad_codes': 0, 'csv_json_inconsistent': 0, 'csv_checked': 9, 'videos_all_annotators_dropped': [], 'videos_some_annotators_dropped': 0, 'frames_are_decoded': True}
- agreement (4 multi-annotator videos): exact 0.818 on frames all annotators mark washing; is_washing agreement 0.792 (kappa 0.595); kappa 8-class all frames pooled 0.490, washing frames pooled 0.547; pair-macro 0.490 / 0.547; Fleiss {}
- strict majority kept 1525 of 1715 frames; lost to +-15 frame margin 469 (kept 1056)
- training-label seconds (consensus, ours8): {'other': 36.3, 'palm to palm': 0.5, 'back of hands': 0.0, 'between fingers': 0.0, 'backs of fingers': 0.1, 'thumbs': 0.0, 'fingertips': 0.0, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 21.2, 'ignored (no consensus / margin)': 17.7}

### metc
- videos 212, hours 3.85, resolutions {'640x480': 212}, fps {16.0: 212}
- labels: {'annotation_files': 212, 'parse_errors': 0, 'length_mismatch': 0, 'length_diff_hist': {}, 'bad_codes': 0, 'csv_json_inconsistent': 0, 'csv_checked': 0, 'videos_all_annotators_dropped': [], 'videos_some_annotators_dropped': 0, 'frames_are_decoded': True}
- training-label seconds (consensus, ours8): {'other': 0.0, 'palm to palm': 1376.8, 'back of hands': 1533.6, 'between fingers': 1382.2, 'backs of fingers': 1192.1, 'thumbs': 1344.0, 'fingertips': 1648.9, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 4497.0, 'ignored (no consensus / margin)': 895.6}

### kaggle
- videos 300, hours 1.08, resolutions {'720x480': 204, '1920x1080': 96}, fps {30.0: 300}
- labels: {'annotation_files': 0, 'parse_errors': 0, 'length_mismatch': 0, 'length_diff_hist': {}, 'bad_codes': 0, 'csv_json_inconsistent': 0, 'csv_checked': 0, 'videos_all_annotators_dropped': [], 'videos_some_annotators_dropped': 0, 'frames_are_decoded': True}
- training-label seconds (consensus, ours8): {'other': 0.0, 'palm to palm': 392.0, 'back of hands': 651.3, 'between fingers': 326.0, 'backs of fingers': 693.1, 'thumbs': 666.5, 'fingertips': 589.2, 'wrists': 555.3, 'rubbing, no step (other-or-wrists)': 0.0, 'ignored (no consensus / margin)': 0.0}

## Class seconds per split

- **train** (962 videos): {'other': 7058.3, 'palm to palm': 1986.0, 'back of hands': 2377.5, 'between fingers': 1603.2, 'backs of fingers': 1897.2, 'thumbs': 1814.5, 'fingertips': 2009.6, 'wrists': 436.8, 'rubbing, no step (other-or-wrists)': 12075.7, 'ignored (no consensus / margin)': 3958.2}
- **val** (83 videos): {'other': 0.0, 'palm to palm': 341.8, 'back of hands': 393.7, 'between fingers': 340.6, 'backs of fingers': 342.0, 'thumbs': 361.4, 'fingertips': 342.6, 'wrists': 57.6, 'rubbing, no step (other-or-wrists)': 915.4, 'ignored (no consensus / margin)': 182.1}
- **test** (78 videos): {'other': 0.0, 'palm to palm': 325.8, 'back of hands': 413.7, 'between fingers': 277.6, 'backs of fingers': 325.8, 'thumbs': 372.8, 'fingertips': 414.7, 'wrists': 60.9, 'rubbing, no step (other-or-wrists)': 921.8, 'ignored (no consensus / margin)': 191.7}

Missing classes per split: {'train': [], 'val': [], 'test': []}

### Per split and source

- train/pskus: {'other': 7022.0, 'palm to palm': 884.4, 'back of hands': 1000.0, 'between fingers': 513.2, 'backs of fingers': 679.8, 'thumbs': 538.2, 'fingertips': 528.8, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 9394.8, 'ignored (no consensus / margin)': 3418.6}
- train/jurmala: {'other': 36.3, 'palm to palm': 0.5, 'back of hands': 0.0, 'between fingers': 0.0, 'backs of fingers': 0.1, 'thumbs': 0.0, 'fingertips': 0.0, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 21.2, 'ignored (no consensus / margin)': 17.7}
- val/metc: {'other': 0.0, 'palm to palm': 287.5, 'back of hands': 283.1, 'between fingers': 284.2, 'backs of fingers': 227.0, 'thumbs': 257.4, 'fingertips': 281.3, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 915.4, 'ignored (no consensus / margin)': 182.1}
- train/metc: {'other': 0.0, 'palm to palm': 817.4, 'back of hands': 906.9, 'between fingers': 854.1, 'backs of fingers': 711.5, 'thumbs': 798.0, 'fingertips': 1017.2, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 2659.8, 'ignored (no consensus / margin)': 521.8}
- test/metc: {'other': 0.0, 'palm to palm': 271.8, 'back of hands': 343.6, 'between fingers': 243.8, 'backs of fingers': 253.6, 'thumbs': 288.6, 'fingertips': 350.4, 'wrists': 0.0, 'rubbing, no step (other-or-wrists)': 921.8, 'ignored (no consensus / margin)': 191.7}
- train/kaggle: {'other': 0.0, 'palm to palm': 283.7, 'back of hands': 470.6, 'between fingers': 235.9, 'backs of fingers': 505.8, 'thumbs': 478.3, 'fingertips': 463.6, 'wrists': 436.8, 'rubbing, no step (other-or-wrists)': 0.0, 'ignored (no consensus / margin)': 0.0}
- val/kaggle: {'other': 0.0, 'palm to palm': 54.3, 'back of hands': 110.6, 'between fingers': 56.3, 'backs of fingers': 115.0, 'thumbs': 104.0, 'fingertips': 61.3, 'wrists': 57.6, 'rubbing, no step (other-or-wrists)': 0.0, 'ignored (no consensus / margin)': 0.0}
- test/kaggle: {'other': 0.0, 'palm to palm': 54.0, 'back of hands': 70.1, 'between fingers': 33.8, 'backs of fingers': 72.3, 'thumbs': 84.2, 'fingertips': 64.3, 'wrists': 60.9, 'rubbing, no step (other-or-wrists)': 0.0, 'ignored (no consensus / margin)': 0.0}

## PSKUS departments (consensus seconds)

- Ķirurģija [train]: 325 videos, 318 multi-annotator; {'other': 3297.5, 'palm to palm': 735.0, 'back of hands': 875.5, 'between fingers': 476.8, 'backs of fingers': 632.3, 'thumbs': 506.1, 'fingertips': 509.8, 'wrists': 0.0, 'rubbing no step': 6954.6}
- Neiroloģija- Aprūpes palāta [train]: 240 videos, 110 multi-annotator; {'other': 3166.8, 'palm to palm': 119.4, 'back of hands': 86.7, 'between fingers': 23.3, 'backs of fingers': 20.7, 'thumbs': 14.2, 'fingertips': 10.2, 'wrists': 0.0, 'rubbing no step': 2106.4}
- Endokrinoloģija [train]: 2 videos, 2 multi-annotator; {'other': 8.4, 'palm to palm': 3.1, 'back of hands': 2.0, 'between fingers': 0.0, 'backs of fingers': 2.4, 'thumbs': 1.1, 'fingertips': 0.0, 'wrists': 0.0, 'rubbing no step': 14.8}
- Neiroloģija 20B [train]: 39 videos, 37 multi-annotator; {'other': 549.4, 'palm to palm': 27.0, 'back of hands': 35.7, 'between fingers': 13.0, 'backs of fingers': 24.4, 'thumbs': 16.7, 'fingertips': 8.8, 'wrists': 0.0, 'rubbing no step': 319.0}

## Suggested class weights (train split, inverse-sqrt seconds, mean 1)
{'other': 0.485, 'palm to palm': 0.914, 'back of hands': 0.835, 'between fingers': 1.017, 'backs of fingers': 0.935, 'thumbs': 0.956, 'fingertips': 0.909, 'wrists': 1.949}
