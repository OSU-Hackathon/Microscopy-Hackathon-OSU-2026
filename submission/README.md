Autonomous Nanoparticle Search and Zone-Axis Alignment
=====================================================
MLM3 Microscopy Hackathon 2026 | Challenge 3.11 (tem_zone_axis)
The Ohio State University | Joshua Maile, Xiangchao Ma, Wayland Fung, and Galileo Resca-Candini

Our software aligns the microscope column, locates and centres a crystalline
nanoparticle, and uses electron diffraction to tilt it onto a low-index zone
axis. It then records a high-resolution TEM image at Scherzer defocus. The
pipeline uses only AutoScript calls and has no access to the digital twin's
hidden ground truth.

In the demo run, the pipeline finished in 81 seconds with a residual
misorientation of 1.06 mrad and a score of 0.836. The report details how
performance varied across specimens and where the method still struggles.

Submission files
----------------
- [Two-page report on methods, results, and limits](zone_axis_summary.pdf)
- [Editable Word version of the report](zone_axis_summary.docx)
- [Video presentation and demonstration](zone_axis_video_slides.mp4)
- [Editable PowerPoint slides](zone_axis_video_slides.pptx)

Team contributions
------------------
### Joshua Maile
  Built the core pipeline, including screen-current column alignment,
  eucentric height adjustment, particle search, and zone-axis estimation
  from multiple diffraction patterns. Integrated the team's methods and
  tested the full workflow across specimens and random seeds.

### Xiangchao Ma
  Developed the fallback method that fits whole diffraction patterns to
  candidate crystal structures and identifies the nearest low-index zone
  axis. Added microscope state checks before each stage and a final check
  that the crystal is centred before image acquisition.

### Wayland Fung
  Optimised the pivot-point alignment routine to reduce setup time.
  Explored automated particle recognition using a convolutional neural
  network (CNN) to identify candidate particles in microscope images.

### Galileo Resca-Candini
  Built an independent alignment pipeline with a diffraction indexer and
  fast Fourier transform (FFT) analysis. The team used this pipeline to
  compare approaches to estimating crystal orientation.

Source code and reproduction
----------------------------
Repository (main)
  https://github.com/OSU-Hackathon/Microscopy-Hackathon-OSU-2026

Submitted version (66f8a1e)
  https://github.com/OSU-Hackathon/Microscopy-Hackathon-OSU-2026/tree/66f8a1e574a479d35c5af1351bbfcd6185ca0b21

1. Follow the repository README to set up the challenge environment.
2. Locate solution.py, which exposes run(microscope, sample, out_dir).
3. From the MLM3_Challenges directory, run the command below. Replace
   /path/to/solution.py with the full path to the entry point.

    python -m mlm3.zone_axis /path/to/solution.py --seed 2026
