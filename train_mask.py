# import packages
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.models as models
import os
import datetime
import wandb
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--batch_size",type=float, default=64)
parser.add_argument("--model_type",type=str, default='resnet50')
args = parser.parse_args()



# transforms for image augmentation
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(112, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1),
])

val_transform = torchvision.transforms.Compose([
    transforms.CenterCrop((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225]),
])



train_path = "train/"
val_path = "val/"
BATCH_SIZE=args.batch_size

# write ImageFolder code below
train_data = torchvision.datasets.ImageFolder(root=train_path, 
                                              transform = train_transform)

val_data = torchvision.datasets.ImageFolder(root=val_path, 
                                              transform = val_transform)

# # check the label
# print(train_data.class_to_idx)
# print(val_data.class_to_idx)


train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle = True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=True)


# assign device cpu or gpu
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# load model and change the # of classes
if args.model_type == 'resnet50':
  model = models.resnet50()
elif args.model_type=='resnet18':
  model = models.resnet18()
elif args.model_type=='resnet34':
  model=models.resnet34()
elif args.model_type=='vgg11':
  model=models.vgg11_bn()
elif args.model_type=='vgg16':
  model=models.vgg16_bn()
elif args.model_type=='vgg19':
  model=models.vgg19_bn()

if 'resnet' in args.model_type:
  model.fc = nn.Linear(model.fc.in_features, 1)
elif 'vgg' in args.model_type:
  model.classifier[6] = nn.Linear(model.classifier[6].in_features, 1)

model = model.to(device)

# optimizer, loss, scheduler
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
criterion = nn.BCEWithLogitsLoss()
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer,
                                              lr_lambda=lambda epoch: 0.95 ** epoch)
num_epochs=100

wandb.login()

# use wandb.init
wandb.init(project='mask', config={
    'lr':args.lr,
    'dropout':0.0,
    'architecture':args.model_type,
    'batch_size':args.batch_size,
})

def create_dir():
  save_path = "result/" +  datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{args.model_type}_lr_{args.lr}_bs_{args.batch_size}" + "/"
  os.makedirs(save_path, exist_ok=True)
  return save_path



def train_model(save_path):
  print('Training...')
  train_losses = []
  val_losses = []

  for epoch in range(num_epochs):
    running_loss = 0
    correct, total = 0, 0
    for inputs, labels in train_loader:
      inputs, labels = inputs.to(device), labels.to(device)
      optimizer.zero_grad()
      outputs = model(inputs)
      labels = labels.unsqueeze(1).float()
      loss = criterion(outputs, labels)
      loss.backward()
      optimizer.step()
      running_loss += loss.item()

      # Accuracy Cal.
      predicted = (outputs >= 0.5).float()
      correct += (predicted == labels).sum().item()
      total += labels.shape[0]

    train_accuracy = correct / total


    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)


    val_running_loss = 0
    val_correct, val_total = 0, 0

    for val_inputs, val_labels in val_loader:
      val_inputs, val_labels = val_inputs.to(device), val_labels.to(device)
      val_outputs = model(val_inputs)
      val_labels = val_labels.unsqueeze(1).float()
      val_loss = criterion(val_outputs, val_labels)
      val_running_loss += val_loss.item()

      # Accuracy Cal.
      val_predicted = (val_outputs >= 0.5).float()
      val_correct += (val_predicted == val_labels).sum().item()
      val_total += val_labels.shape[0]

    val_accuracy = val_correct / val_total

    avg_val_loss = val_running_loss / len(val_loader)
    val_losses.append(avg_val_loss)  

    scheduler.step()
    
    print(f"Epoch {epoch+1}/{num_epochs}, "
          f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.4f}, "
          f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
    
    wandb.log({'train_acc':train_accuracy, 'val_acc':val_accuracy,
            'train_loss':avg_train_loss, 'val_loss':avg_val_loss})
    
    torch.save(model.state_dict(), os.path.join(save_path, f'_epoch_{epoch:03d}.pt'))

  return None



if __name__ == "__main__":
    print('[CONFIG]')
    print(f'Learning Rate: {args.lr}, batch_size: {args.batch_size}, model_type: {args.model_type}')
    save_path = create_dir()
    train_model(save_path)