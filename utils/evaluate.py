import torch

def evaluate(model, testloader):
    correct = 0
    total = 0

    model.eval()

    with torch.no_grad():
        for images, labels in testloader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total * 100
    print(f"Accuracy: {accuracy:.2f}%")