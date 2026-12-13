# References & Dataset Licensing

All references distinguish peer-reviewed papers, technical white papers, and official software/dataset documentation. **This work is an academic project submission and is not published, peer-reviewed, or certified by IEEE.**

## Peer-Reviewed Publications

1. J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," *Proc. IEEE CVPR*, 2016, pp. 779–788. DOI: `10.1109/CVPR.2016.91`.
2. T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick, "Microsoft COCO: Common Objects in Context," *Computer Vision – ECCV 2014*, LNCS vol. 8693, 2014, pp. 740–755. DOI: `10.1007/978-3-319-10602-1_48` (arXiv DOI: `10.48550/arXiv.1405.0312`).
3. P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, and H. Ling, "Detection and Tracking Meet Drones Challenge," *IEEE Trans. Pattern Anal. Mach. Intell. (TPAMI)*, vol. 44, no. 11, pp. 7380–7399, 2022. DOI: `10.1109/TPAMI.2021.3119563`.
4. Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," *Computer Vision – ECCV 2022*, LNCS vol. 13682, 2022, pp. 1–21. DOI: `10.1007/978-3-031-20047-2_1` (arXiv DOI: `10.48550/arXiv.2110.06864`).
5. B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko, "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference," *Proc. IEEE/CVF CVPR*, 2018, pp. 2704–2713. DOI: `10.1109/CVPR.2018.00286`.

## Technical White Papers

6. M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, and T. Blankevoort, "A White Paper on Neural Network Quantization," *arXiv:2106.08295*, Qualcomm AI Research, June 2021.

## Official Documentation & Software

7. Ultralytics, *Ultralytics YOLO26 & ONNX Export / Quantization Documentation* (`ultralytics==8.4.151`): https://docs.ultralytics.com/
8. Microsoft & Contributors, *ONNX Runtime Quantization (`QuantFormat.QOperator`, `QDQ`, `CPUExecutionProvider`, `onnxruntime==1.32.0`)*: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
9. Linux Foundation AI & Data, *ONNX Specification (`opset=18`, `QLinearConv`, `QLinearMatMul`)*: https://onnx.ai/
10. PyAV & FFmpeg Developers, *PyAV Documentation (`av==19.1.0`)*: https://pyav.org/

## Dataset Licensing Attribution

- **COCO 2017 (`1,300` curated training/eval images):** Annotations are licensed under **CC BY 4.0**, while individual source images remain governed by their respective **Flickr contributor copyright / Flickr Terms of Use** (https://cocodataset.org/#termsofuse).
- **VisDrone2019-DET (`59` elevated-view images):** Released under **CC BY-NC-SA 3.0** for academic/non-commercial research (https://github.com/VisDrone/VisDrone-Dataset).
- Accordingly, third-party dataset images and annotations are excluded from redistribution in this repository.
