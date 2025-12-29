import matplotlib.pyplot as plt
import sklearn.decomposition as skdec
import pickle as pkl
from aae_model import AAE, GradReversal
import numpy as np
import torch
import torch.distributions as distr
import torch.nn.functional as func
import os

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

#Load the model and the dataset
with open("./trained_aae.pkl", "rb") as file:
    pkl_dict = pkl.load(file)
    aae_model = pkl_dict['aae_model']

with open('./data_split.pkl', "rb") as file:
    data_dict = pkl.load(file)

# Convert data to tensors
x_train, y_train = torch.tensor(data_dict["mnist_x_train"], dtype=torch.float32, device=aae_model.device)/255, torch.tensor(data_dict["mnist_y_train"], dtype=torch.long, device=aae_model.device)
x_test, y_test = torch.tensor(data_dict["mnist_x_test"], dtype=torch.float32, device=aae_model.device)/255, torch.tensor(data_dict["mnist_y_test"], dtype=torch.long, device=aae_model.device)

# Plot performance aspects of the model at various checkpoints
checkpoints_list = aae_model.checkpoints
recon_idx = [10,20,30,40,50,60,70,80,90,100]

fig1, ax1 = plt.subplots(figsize=(4,12), ncols=2, nrows=len(checkpoints_list))
fig2, ax2 = plt.subplots(figsize=(8, 8), ncols=len(checkpoints_list), nrows=1)
fig3, ax3 = plt.subplots(figsize=(8, 8), ncols=len(checkpoints_list), nrows=1)
cmap = { 0: "#1f77b4",  1: "#ff7f0e",  2: "#2ca02c", 3: "#d62728", 4: "#9467bd",\
         5: "#8c564b", 6: "#e377c2",7: "#7f7f7f",8: "#bcbd22", 9: "#17becf" }
for idx, checkpoint in enumerate(checkpoints_list):
    # Run the data through the model
    aae_model.load_checkpoint( checkpoint )
    recon_train, latent_style_train, latent_class_train = aae_model.forward_ae(x_train)
    recon_test, latent_style_test, latent_class_test = aae_model.forward_ae(x_test)

    # PCA transofrm latent representations
    pca_obj = skdec.PCA(n_components=2)
    style_train_pca = pca_obj.fit_transform(latent_style_train.cpu().detach().numpy())
    style_test_pcs = pca_obj.fit_transform(latent_style_test.cpu().detach().numpy())

    # Plot PC1/PC2 of the latent layer
    colors = [cmap[num] for num in y_train.cpu().detach().numpy()]
    ax1[idx, 0].scatter(style_train_pca[:,0], style_train_pca[:,1], c=colors, s=3, alpha=0.1)
    ax1[idx, 0].set_title(f"PCA Style Vector, Train at Epoch {checkpoint}", fontsize=4)
    ax1[idx, 0].set_xlabel("PC1", fontsize=4)
    ax1[idx, 0].set_ylabel("PC2", fontsize=4)
    ax1[idx, 0].tick_params(axis='x', labelsize=4)
    ax1[idx, 0].tick_params(axis='y', labelsize=4)

    colors = [cmap[num] for num in y_test.cpu().detach().numpy()]
    ax1[idx, 1].scatter(style_test_pcs[:,0], style_test_pcs[:,1], c=colors, s=2, alpha=0.1)
    ax1[idx, 1].set_title(f"PCA Style Vector, Test at Epoch {checkpoint}", fontsize=4)
    ax1[idx, 1].set_xlabel("PC1", fontsize=4)
    ax1[idx, 1].set_ylabel("PC2", fontsize=4)
    ax1[idx, 1].tick_params(axis='x', labelsize=4)
    ax1[idx, 1].tick_params(axis='y', labelsize=4)

    # Plot samples from the test set along with their reconstructions
    orig, recon = x_test[recon_idx].cpu().detach().numpy(), recon_test[recon_idx].cpu().detach().numpy()
    orig = orig.reshape(28*len(recon_idx),28)
    recon = recon.reshape(28*len(recon_idx),28)
    combined = np.hstack((orig,recon))
    ax2[idx].imshow(combined, cmap='gray')
    ax2[idx].set_ylabel(f"Test Set Recon, Epoch {checkpoint}")
    ax2[idx].set_yticks([])
    ax2[idx].set_xticks([])

    if idx == 0:
        std_norm = distr.MultivariateNormal(torch.zeros_like(latent_style_train[0,:]).cpu(), torch.eye(latent_style_train.shape[1]).cpu())
        categ = distr.Categorical(torch.ones_like(latent_class_train[0,:]).cpu())
        style_sample = std_norm.sample(sample_shape=(14,))
        class_sample = categ.sample(sample_shape=(7,))
        class_sample = torch.cat([class_sample, class_sample])
        class_sample = func.one_hot(class_sample, num_classes=10)
        decoder_in = torch.cat((style_sample, class_sample), dim=1).to(aae_model.device)
    decoder_out = aae_model.decoder(decoder_in)
    recon = decoder_out.cpu().detach().numpy().reshape(392,28)
    ax3[idx].imshow(recon, cmap='gray')
    ax3[idx].set_ylabel(f"New Recon from Latent Input, Epoch {checkpoint}")
    ax3[idx].set_yticks([])
    ax3[idx].set_xticks([])


fig1.savefig("latent_space_pca.png", dpi=400, bbox_inches='tight')
fig2.savefig("test_reconstruction.png", dpi=200, bbox_inches='tight')
fig3.savefig("generated_samples.png", dpi=200, bbox_inches='tight')

print("Done")



