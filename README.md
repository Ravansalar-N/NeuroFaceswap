This is the repository for deidentification by SimSwap preserving PD signs.

It needs python 3.10 and torch 2.10.
Other requirements are mentioned in environment.yml.

You should download the required checkpoints fron [here](https://drive.google.com/drive/folders/19OpSU9QNPCjZbzp1dJTaQEkdm4ubk9ye?usp=drive_link).

Copy arcface_checkpoint.tar into ./arcface_model.

Copy buffalo_l.zip into ./insightface_func/models and unzip it.

Copy OpenGprahAU-ResNet50_second_stage.pth and resnet50-19c8e357.pth into ./OpenGraphAU_ckp.

Copy 79999_iter.pth into ./parsing_model/checkpoint.

Copy people to ./checkpoints.

You should first convert your videos to images in folders. 
Each folder contains images of one subject. 
Then run the preprocess_dataset.py to crop the images (change the SOURCE_ROOT and DEST_ROOT according to your data).

