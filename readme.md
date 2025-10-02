# **Image Restoration**

This repository contains models, training and testing code for project - _U-Shaped Encoder-Decoder Transformer for Image Denoising and Deblurring_ done as a course project for _Advanced Image Processing_ during Jan-Apr 2025 Sem. Note: The code partly takes the model functions from [Wang_2022_CVPR](https://github.com/ZhendongWang6/Uformer) (Base Paper). However, rest of the improvements done like addition of Sobel Filter, Attention based Encoder Decoder Fusion are our implementations.

Here, we used a transformer based encoder decoder architecture to perform image deblurring on [GoPro](https://www.kaggle.com/datasets/rahulbhalley/gopro-deblur) dataset and image denoising on [SIDD](https://abdokamel.github.io/sidd/) dataset.

## Our Approach
### Base Approach:
- Window based self attention to reduce computational cost in computing attention over high resolution images.
- Locally enhanced feed forward network
- Global inductive bias modulator to learn correlation between degradation pattern in different windows
Above implementations were already available in Base paper. Below is the improvement done by us - 

### Improvement:
- High frequency sobel filter for enhanced edge restoration while deblurring
- Attention based encoder-decoder feature fusion

## Results:

- We trained the model only on GoPro and tested it on both GoPro and RealBlur-R and RealBlur-J. We obtained comparative results with the paper in 1500 iterations only compared to 3000 iterations in the paper.
- Similarly, we trained the model on SIDD and tested the same on it. We trained our model for 160 epochs compared to 256 epochs in paper.
![Results](images/psnr_ssim_results.png)

- Given below are some results of images that were deblurred and denoised - 
![Results of Image Denoising on SIDD](images/denoise_results.png)
![Results of Image Deblurring on GoPro](images/deblur_results.png)

- We also showed how the introduction of high frequency sobel filter improves the high frequency image content in the image. below figure shows the magnitude spectrum of ground truth image and deblurred image with and without Sobel filter.

![alt text](images/hf_content.png)

## Training and Testing
Before running training and testing scripts, make sure that the training directory is structured as given below - 

```text
data/
├── deblurring/
│   └── GoPro/
│       ├── test/
│       └── train/
│
└── denoising/
    └── sidd/
        ├── train/
        └── val/
```

Every folder should have two subfolders ```groundtruth``` and ```input``` with the corresponding ```.png``` images.

### Train on GoPro
To train the model run the following command with custom arguments - 
```bash
python -u train/train_deblur.py --arch Uformer_B --batch_size 2 --gpu '7' --train_ps 256 --train_dir data/deblurring/Gopro/train --val_ps 256 --val_dir /data/home/samsadalam/Uformer_Original/datasets/deblurring/Gopro/test --env _0706 --mode deblur --nepoch 100 --checkpoint 50 --dataset GoPro --warmup --save_dir /data/home/samsadalam/image_restoration/outputs
```
You can add extra arguments for resuming the training from a given checkpoint by introducing two extra arguments 
```bash
 --resume --pretrain_weights /path/to/pretrained/weights.pth
```

### Train on SIDD
To train on SIDD, we divide the images into patches and then feed the patches independently. To generate patches for SIDD you can use the command - 
```bash
python3 generate_patches_SIDD.py --src_dir path/to/SIDD/train --tar_dir path/to/SIDD_patches/train
```
Now this patch image data will be used for trainig. Use the following command the train the denoising model
```bash
python /train/train_denoise.py  --arch Uformer_B --batch_size 4 --gpu 0 --train_ps 128 --train_dir datasets/denoising/sidd/train --env _0706 --val_dir datasets/denoising/SIDD/val --dataset sidd --nepoch 1
```

### Test on GoPro
```bash
python test/test_gopro_hide.py --input_dir ../datasets/deblurring/GoPro/test/ --result_dir ./results/deblurring/GoPro/Uformer_B/ --weights ./logs/motiondeblur/GoPro/Uformer_B/models/model_best.pth
```

### Test on SIDD
```bash
python test/test_sidd.py \
 --input_dir datasets/denoising/SIDD/val --gpus '7' \
 --result_dir results/denoising/sidd_trial/ \
 --weights AIP_Project_Results/denoising/sidd/Uformer_B_0706/models/model_best.pth
``` 