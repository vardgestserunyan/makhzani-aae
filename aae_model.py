import torch
import torch.nn as nn
import torch.nn.functional as func
import torch.distributions as distr
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
import pickle as pkl
import logging
import matplotlib.pyplot as plt
import os




class grad_reversal_func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return ctx.alpha * grad_output.neg(), None
    
class GradReversal(nn.Module):
    def __init__(self, alpha):
        super(GradReversal, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        output = grad_reversal_func.apply(x, self.alpha)
        return output



class AAE(nn.Module):
    def __init__(self, hyper, device):
        super(AAE, self).__init__()

        self.device = device
        self.hyper = hyper
        self.checkpoints = []
        self.init_enc()
        self.init_dec()
        self.init_style_discr()
        self.init_classvec_discr()
        self.init_classif_stylevec()

    def init_enc(self):
        # Define the encoder layers
        encoder_layers = [nn.Linear(hyper['input_size'], hyper['ae_size']),\
                          nn.LeakyReLU(0.2)]
        for _ in range(hyper['ae_depth']-1):
            encoder_layers.extend([nn.Linear(hyper['ae_size'], hyper['ae_size']),\
                                   nn.LeakyReLU(0.2)])
        
        self.encoder = nn.Sequential(*encoder_layers)
        self.latent_style = nn.Linear(hyper['ae_size'], hyper['latent_style_size'])
        self.latent_class = nn.Sequential( nn.Linear(hyper['ae_size'], hyper['num_classes']),\
                                           nn.Softmax(dim=1) )

    def init_dec(self):
        # Define the decoder layers
        decoder_layers = [nn.Linear(hyper['latent_style_size']+hyper['num_classes'], hyper['ae_size']),\
                          nn.LeakyReLU(0.2)]
        for _ in range(hyper['ae_depth']-1):
            decoder_layers.extend([nn.Linear(hyper['ae_size'], hyper['ae_size']),\
                                   nn.LeakyReLU(0.2)])
        decoder_layers.extend([nn.Linear(hyper['ae_size'], hyper['input_size'])])

        self.decoder = nn.Sequential(*decoder_layers)

    def init_style_discr(self):
        # Define the style discriminator layers
        style_discr_layers = [nn.Linear(hyper['latent_style_size'], hyper['discr_size']),\
                              nn.LeakyReLU(0.2)]
        for _ in range( hyper['discr_depth']-1):
            style_discr_layers.extend( [nn.Linear(hyper['discr_size'], hyper['discr_size']),\
                                        nn.LeakyReLU(0.2)] )
        style_discr_layers.extend([nn.Linear(hyper['discr_size'], 2)])

        self.discr_style = nn.Sequential(*style_discr_layers)

    def init_classvec_discr(self):
        # Define the class discriminator layers
        classvec_discr_layers = [nn.Linear(hyper['num_classes'], hyper['discr_size']),\
                                 nn.LeakyReLU(0.2)]
        for _ in range( hyper['discr_depth']-1):
            classvec_discr_layers.extend( [nn.Linear(hyper['discr_size'], hyper['discr_size']),\
                                        nn.LeakyReLU(0.2)] )
        classvec_discr_layers.extend([nn.Linear(hyper['discr_size'], 2)])

        self.discr_class = nn.Sequential(*classvec_discr_layers)

    def init_classif_stylevec(self):
        # Define the class discriminator for style vector
        classif_stylevec_layers = [GradReversal(alpha=1.0),\
                                   nn.Linear(hyper['latent_style_size'], hyper['discr_size']),\
                                   nn.LeakyReLU(0.2)]
        for _ in range( hyper['discr_depth'] ):
            classif_stylevec_layers.extend( [nn.Linear(hyper['discr_size'], hyper['discr_size']),\
                                        nn.LeakyReLU(0.2)] )
        classif_stylevec_layers.extend([nn.Linear(hyper['discr_size'], 10),
                                        nn.Softmax(dim=1)])

        self.classif_stylevec = nn.Sequential(*classif_stylevec_layers)


    def forward_ae(self, model_input):
        encoder_out = self.encoder(model_input)
        latent_style = self.latent_style(encoder_out)
        latent_class = self.latent_class(encoder_out)
        decoder_in = torch.cat((latent_style, latent_class), dim=1)
        decoder_out = self.decoder(decoder_in)

        return decoder_out, latent_style, latent_class

    def forward_discr(self, latent_style, latent_class):
        style_pred = self.discr_style(latent_style)
        class_pred = self.discr_class(latent_class)
        class_pred_fromstyle = self.classif_stylevec(latent_style)
        
        return style_pred, class_pred, class_pred_fromstyle

    def train_test_er(self, train_loader, test_loader, optim_dict, num_epochs, logger=None):
        logger.info("________________STARTED TRAINING________________")

        self.to(self.device)
        self.train()
        optim_recon, optim_discr, optim_gen, optim_classif = optim_dict['recon'], optim_dict['discr'], optim_dict['gen'], optim_dict['classif']
        
        lr_lambda = lambda epoch: 0.1 if epoch>70 else (0.5 if epoch>30 else 1)
        sched_recon, sched_discr = LambdaLR(optim_recon, lr_lambda=lr_lambda), LambdaLR(optim_discr, lr_lambda=lr_lambda)
        sched_gen, sched_classif = LambdaLR(optim_gen, lr_lambda=lr_lambda), LambdaLR(optim_classif, lr_lambda=lr_lambda)

        style_distr = distr.MultivariateNormal( torch.zeros(self.hyper['latent_style_size']), torch.eye(self.hyper['latent_style_size']) )
        class_distr = distr.Categorical( torch.ones(self.hyper['num_classes']) )
       
        train_recon_loss, test_recon_loss = torch.zeros(num_epochs), torch.zeros(num_epochs)
        train_discr_loss, test_discr_loss = torch.zeros(num_epochs), torch.zeros(num_epochs)
        train_classif_loss, test_classif_loss = torch.zeros(num_epochs), torch.zeros(num_epochs)
        for epoch in range(num_epochs):

            for idx, batch in enumerate(train_loader):
                x_in, y_in = batch
                x_in, y_in = x_in.to(self.device), y_in.to(self.device)

                # Train the Reconstruction
                decoder_out, latent_style, latent_class = self.forward_ae(x_in)
                loss_recon = self.loss_fcn_recon(decoder_out, x_in)
                optim_recon.zero_grad()
                loss_recon.backward()
                optim_recon.step()
                

                # Train the Discrimination
                decoder_out, latent_style, latent_class = self.forward_ae(x_in)
                style_rand = style_distr.sample(sample_shape=(x_in.shape[0],)).to(self.device)
                class_rand = class_distr.sample(sample_shape=(x_in.shape[0],)).to(self.device)
                class_rand = func.one_hot(class_rand, num_classes=10).float()
                class_rand = class_rand + 0.05*torch.rand_like(class_rand)
                class_rand = class_rand / class_rand.sum(dim=1, keepdim=True)

                style_input = torch.cat((style_rand, latent_style.detach()), dim=0)
                class_input = torch.cat((class_rand, latent_class.detach()), dim=0)

                style_pred, class_pred, _ = self.forward_discr(style_input, class_input)
                tgt = torch.cat((torch.zeros(x_in.shape[0], dtype=torch.long), torch.ones(x_in.shape[0], dtype=torch.long)), dim=0).to(self.device)
                
                loss_discr = self.loss_fcn_discr(style_pred, class_pred, tgt)
                optim_discr.zero_grad()
                loss_discr.backward()
                optim_discr.step()     
       

                if idx == 0:
                    logger.info(f"latent_style FAKE: {sum(style_pred[:200,0]>style_pred[:200,1])}")
                    logger.info(f"latent_style REAL: {sum(style_pred[200:,0]<style_pred[200:,1])}")
                    logger.info(f"latent_class FAKE: {sum(class_pred[:200,0]>class_pred[:200,1])}")
                    logger.info(f"latent_class REAL: {sum(class_pred[200:,0]<class_pred[200:,1])}")
                    logger.info("-- -- -- -- -- -- --")

                # Train the Generation
                _, latent_style, latent_class = self.forward_ae(x_in)
                style_pred, class_pred, class_pred_fromstyle = self.forward_discr(latent_style, latent_class)

                tgt = torch.zeros(x_in.shape[0], dtype=torch.long).to(self.device)

                loss_gen = self.loss_fcn_gen(style_pred, class_pred, tgt)
                optim_gen.zero_grad()
                loss_gen.backward()
                optim_gen.step()


                if idx == 0:
                    logger.info(f"latent_style_mean: {latent_style.mean(dim=0)}")
                    logger.info(f"latent_style_std: {latent_style.std(dim=0)}")
                    logger.info(f"latent_style REAL: {sum(style_pred[:,0]<style_pred[:,1])}")
                    logger.info(f"latent_class REAL: {sum(class_pred[:,0]<class_pred[:,1])}")
                    logger.info(f"loss: {loss_gen.item()}")
                    logger.info("-- -- -- -- -- -- --")

                # Shift class info to the class vector and away from the style vector
                _, latent_style, latent_class = self.forward_ae(x_in)
                _, _, class_pred_fromstyle = self.forward_discr(latent_style, latent_class)
                loss_classif = self.loss_fcn_classif(latent_class, class_pred_fromstyle, y_in)
                optim_classif.zero_grad()
                loss_classif.backward()
                optim_classif.step()

                train_recon_loss[epoch] += loss_recon.item()
                train_discr_loss[epoch] += loss_discr.item() 
                train_classif_loss[epoch] += loss_gen.item()


                logger.info(f"Epoch {epoch}, Batch {idx}: Recon: {loss_recon:0.3g} | Discr: {loss_discr:0.3g} | Gen: {loss_gen:0.3g} | Classif: {loss_classif:0.3g}")
            
            train_losses = train_recon_loss/(idx+1), train_discr_loss/(idx+1), train_classif_loss/(idx+1)

            sched_recon.step()  
            sched_discr.step()  
            sched_gen.step()  
            sched_classif.step()  

            self.eval()
            with torch.no_grad():
                for idx, batch in enumerate(test_loader):
                    x_in, y_in = batch
                    x_in, y_in = x_in.to(self.device), y_in.to(self.device)

                    # Get the test loss for the Reconstruction
                    decoder_out, latent_style, latent_class = self.forward_ae(x_in)
                    loss_recon = self.loss_fcn_recon(decoder_out, x_in)

                    # Get the test loss for the Discrimination
                    style_rand = style_distr.sample(sample_shape=(x_in.shape[0],)).to(self.device)
                    class_rand = class_distr.sample(sample_shape=(x_in.shape[0],)).to(self.device)
                    class_rand = func.one_hot(class_rand, num_classes=10).float()
                    class_rand = class_rand + 0.05*torch.rand_like(class_rand)
                    class_rand = class_rand / class_rand.sum(dim=1, keepdim=True)

                    style_input = torch.cat((style_rand, latent_style.detach()), dim=0)
                    class_input = torch.cat((class_rand, latent_class.detach()), dim=0)

                    style_pred, class_pred, class_pred_fromstyle = self.forward_discr(style_input, class_input)
                    tgt = torch.cat((torch.zeros(x_in.shape[0], dtype=torch.long), torch.ones(x_in.shape[0], dtype=torch.long)), dim=0).to(self.device)
                    
                    loss_discr = self.loss_fcn_discr(style_pred, class_pred, tgt)

                    # Get the test loss for the Classification
                    loss_classif = self.loss_fcn_classif(latent_class, class_pred_fromstyle[x_in.shape[0]:,], y_in)

                    # Add the losses batch-wise
                    test_recon_loss[epoch] += loss_recon.item()
                    test_discr_loss[epoch] += loss_discr.item()
                    test_classif_loss[epoch] += loss_classif.item()

            
            # Save the state of the model every 25 epochs
            if epoch%50 == 49:
                if not os.path.isdir("./checkpoints"):
                    os.mkdir("./checkpoints")
                path = f"./checkpoints/aae_epoch_{epoch}.pth"
                torch.save(aae_model.state_dict(), path)
                self.checkpoints.append(epoch)

            logger.info(f"======== END OF EPOCH {epoch} ===========")

            
            test_losses = test_recon_loss/(idx+1), test_discr_loss/(idx+1), test_classif_loss/(idx+1)

        return train_losses, test_losses


    def loss_fcn_recon(self, decoder_out, x_in):
        loss_recon = 2*func.mse_loss(decoder_out, x_in)
        
        return loss_recon

    def loss_fcn_discr(self, style_pred, class_pred, tgt):
        loss_style = func.cross_entropy(style_pred, tgt)
        loss_class = func.cross_entropy(class_pred, tgt)
        loss_discr = loss_style + loss_class
        
        return loss_discr

    def loss_fcn_gen(self, style_pred, class_pred, tgt):
        loss_style = func.cross_entropy(style_pred, tgt)
        loss_class = func.cross_entropy(class_pred, tgt)
        loss_gen = loss_style + loss_class
        
        return loss_gen
    
    def loss_fcn_classif(self, latent_class, class_pred_fromstyle, y_in):
        loss_classif_fromclass = func.nll_loss((latent_class+1e-8).log(), y_in)
        loss_classif_fromstyle = func.nll_loss((class_pred_fromstyle+1e-8).log(), y_in)
        loss_classif = 2*loss_classif_fromclass + loss_classif_fromstyle

        return loss_classif
    
    def load_checkpoint(self, epoch):
        # Enable loading past saved states
        if epoch not in self.checkpoints:
            print("Checkpoint does not exist, \n MODEL NOT UPDATED")
        else:
            path = f"./checkpoints/aae_epoch_{epoch}.pth"
            state_dict = torch.load(path)
            self.load_state_dict(state_dict)
            self.eval()



if __name__ == "__main__":

    torch.manual_seed(12121995)

    with open('./data_split.pkl', "rb") as file:
        data_dict = pkl.load(file)

    logging.basicConfig(filename="aae_logs.log", level=logging.INFO, format='%(asctime)-15s %(message)s')
    logger = logging.getLogger()

    x_train, y_train = torch.tensor(data_dict["mnist_x_train"], dtype=torch.float32)/255, torch.tensor(data_dict["mnist_y_train"], dtype=torch.long)
    x_test, y_test = torch.tensor(data_dict["mnist_x_test"], dtype=torch.float32)/255, torch.tensor(data_dict["mnist_y_test"], dtype=torch.long)

    num_epochs, batch_size = 250, 200
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.mps.is_available() else "cpu")

    hyper = {'input_size': 784, 'ae_size': 784, 'ae_depth': 3, 'latent_style_size': 8, 
            'num_classes': 10, 'discr_size': 96, 'discr_depth': 2}
    aae_model = AAE(hyper, device)

    lr_recon, lr_discr, lr_gen, lr_classif = 5e-5, 5e-5, 1e-4, 1e-4
    optim_recon = Adam(list(aae_model.encoder.parameters())+\
                        list(aae_model.latent_style.parameters())+\
                        list(aae_model.latent_class.parameters())+\
                        list(aae_model.decoder.parameters()), lr=lr_recon)
    optim_discr = Adam(list(aae_model.discr_class.parameters())+\
                        list(aae_model.discr_style.parameters()), lr=lr_discr)
    optim_gen = Adam(list(aae_model.encoder.parameters())+\
                        list(aae_model.latent_style.parameters())+\
                        list(aae_model.latent_class.parameters()),lr=lr_gen)
    optim_classif = Adam(list(aae_model.encoder.parameters())+\
                        list(aae_model.latent_class.parameters())+\
                        list(aae_model.latent_style.parameters())+\
                        list(aae_model.classif_stylevec.parameters()), lr=lr_classif)

    optim_dict = {'recon': optim_recon,\
                'discr': optim_discr,\
                'gen': optim_gen,\
                'classif': optim_classif}


    train_losses, test_losses = aae_model.train_test_er(train_loader, test_loader, optim_dict, num_epochs, logger)
    train_recon, train_discr, train_classif = train_losses
    test_recon, test_discr, test_classif = test_losses

    fig, ax = plt.subplots(figsize=(12,6), ncols=2, nrows=1)
    ax[0].semilogy(range(num_epochs), train_recon)
    ax[0].semilogy(range(num_epochs), train_discr)
    ax[0].semilogy(range(num_epochs), train_classif)
    ax[0].set_title("Train Loss for the AAE Model")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].legend(["Reconstruction", "Discrimination", "Latent Classification"])

    ax[1].semilogy(range(num_epochs), test_recon)
    ax[1].semilogy(range(num_epochs), test_discr)
    ax[1].semilogy(range(num_epochs), test_classif)
    ax[1].set_title("Test Loss for the AAE Model")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].legend(["Reconstruction", "Discrimination", "Classification"])

    fig.savefig("train_test_error.png", dpi=200, bbox_inches='tight')

    with open("./trained_aae.pkl", "wb") as file:
        pkl.dump({'aae_model': aae_model}, file)


