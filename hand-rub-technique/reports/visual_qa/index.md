# Visual QA contact sheets

Sampled with seed 0, up to 24 frames per source and class, frames where all annotators agree (is_washing=1), >= 15 frames from any label change, spread over departments/persons. JPEGs stay local (not committed).

## pskus

- `pskus_c0_other.jpg`: class 0 (other), 24 frames from 20 videos
- `pskus_c1_palm_to_palm.jpg`: class 1 (palm to palm), 24 frames from 19 videos
- `pskus_c2_back_of_hands.jpg`: class 2 (back of hands), 24 frames from 19 videos
- `pskus_c3_between_fingers.jpg`: class 3 (between fingers), 24 frames from 24 videos
- `pskus_c4_backs_of_fingers.jpg`: class 4 (backs of fingers), 24 frames from 19 videos
- `pskus_c5_thumbs.jpg`: class 5 (thumbs), 24 frames from 19 videos
- `pskus_c6_fingertips.jpg`: class 6 (fingertips), 24 frames from 22 videos
- `pskus_c8_not_washing.jpg`: class 8 (not washing), 24 frames from 19 videos
- `pskus_crop_box.jpg`: motion_box crop (green) and MediaPipe hand boxes (red)

## jurmala

- `jurmala_c0_other.jpg`: class 0 (other), 24 frames from 4 videos
- `jurmala_c8_not_washing.jpg`: class 8 (not washing), 24 frames from 5 videos

## metc

- `metc_c0_other.jpg`: class 0 (other), 24 frames from 24 videos
- `metc_c1_palm_to_palm.jpg`: class 1 (palm to palm), 24 frames from 24 videos
- `metc_c2_back_of_hands.jpg`: class 2 (back of hands), 24 frames from 24 videos
- `metc_c3_between_fingers.jpg`: class 3 (between fingers), 24 frames from 24 videos
- `metc_c4_backs_of_fingers.jpg`: class 4 (backs of fingers), 24 frames from 24 videos
- `metc_c5_thumbs.jpg`: class 5 (thumbs), 24 frames from 24 videos
- `metc_c6_fingertips.jpg`: class 6 (fingertips), 24 frames from 24 videos
- `metc_crop_box.jpg`: motion_box crop (green) and MediaPipe hand boxes (red)

## kaggle

- `kaggle_c1_palm_to_palm.jpg`: class 1 (palm to palm), 24 frames from 18 videos
- `kaggle_c2_back_of_hands.jpg`: class 2 (back of hands), 24 frames from 24 videos
- `kaggle_c3_between_fingers.jpg`: class 3 (between fingers), 24 frames from 19 videos
- `kaggle_c4_backs_of_fingers.jpg`: class 4 (backs of fingers), 24 frames from 24 videos
- `kaggle_c5_thumbs.jpg`: class 5 (thumbs), 24 frames from 24 videos
- `kaggle_c6_fingertips.jpg`: class 6 (fingertips), 24 frames from 24 videos
- `kaggle_c7_wrists.jpg`: class 7 (wrists), 24 frames from 24 videos

## Motion-box crop check (handwash.extract.track, MediaPipe conf 0.3 on 240-px-high frames)

Measured only on frames where MediaPipe found a hand, so frames where the hands were missed (and maybe outside the box) are not counted.

| source | videos | frames | frames with hand | hands | hand centre outside crop % | any part outside % | 2-hand frames with a hand outside % |
|---|---|---|---|---|---|---|---|
| pskus | 16 | 116 | 66 | 86 | 1.2 | 3.5 | 10.0 |
| jurmala | 3 | 19 | 14 | 17 | 0.0 | 29.4 | 33.3 |
| metc | 20 | 146 | 117 | 154 | 2.6 | 29.2 | 29.7 |
| kaggle | 20 | 160 | 131 | 172 | 0.0 | 0.6 | 2.4 |
