import torchvision
from torchvision import transforms
import torch
import torch.nn as nn
import torchvision.models as models
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

test_transform = torchvision.transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.CenterCrop((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225]),
])


if __name__ == '__main__':

    # Set Model
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, 1) # when resnet
    # model.classifier[6] = nn.Linear(model.classifier[6].in_features, 1) # when vgg

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.load_state_dict(torch.load('result/20250529-121052_resnet50_lr_0.001_bs_64/resnet_50_scratch_epoch_099.pt', map_location=device))
    model = model.to(device)
    model.eval()
    #

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_path = 'test'
    batch_size = 1
    train_data = torchvision.datasets.ImageFolder(root=test_path,
                                                transform = test_transform)

    test_loader = DataLoader(train_data, batch_size=batch_size, shuffle = True)

    test_correct, test_total = 0, 0
    for test_inputs, test_labels in test_loader:
        test_inputs, test_labels = test_inputs.to(device), test_labels.to(device)
        test_outputs = model(test_inputs)
        test_labels = test_labels.unsqueeze(1).float()

        # Accuracy Cal.
        test_predicted = (test_outputs >= 0.5).float()
        test_correct += (test_predicted == test_labels).sum().item()
        test_total += test_labels.shape[0]
        print(test_labels, test_outputs)

        img_tensor = test_inputs.squeeze(0)  # [3, 112, 112]

        # # Viz.
        # mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
        # std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
        # img_tensor = img_tensor * std + mean  # 정규화 복원

        # # Tensor → numpy → CHW to HWC
        # img_np = img_tensor.permute(1, 2, 0).cpu().numpy()

        # # Plot
        # plt.imshow(img_np)
        # plt.axis('off')
        # plt.show()