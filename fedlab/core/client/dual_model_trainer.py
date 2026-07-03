import torch
from fedlab.core.client.trainer import SerialClientTrainer

class CustomSerialClientTrainer(SerialClientTrainer):
    def __init__(self, 
                 model: torch.nn.Module, 
                 num_clients: int, 
                 cuda: bool, 
                 device: str = None, 
                 personal: bool = True):
        super().__init__(model, num_clients, cuda, device, personal)
        # 为每个客户端维护独立的本地模型
        self.local_models = [
            torch.nn.ModuleDict(model.state_dict()).to(device) if cuda else torch.nn.ModuleDict(model.state_dict())
            for _ in range(num_clients)
        ]
        self.global_optimizers = [None] * num_clients
        self.local_optimizers = [None] * num_clients
        self.criterion = torch.nn.CrossEntropyLoss()
        
    def local_process(self, id_list: list, payload: List[torch.Tensor]):
        """Define the local main process."""
        # Args:
        #     id_list (list): The list consists of client ids.
        #     payload (List[torch.Tensor]): The information that server broadcasts to clients.
        raise NotImplementedError()
                
    @property
    def uplink_package(self) -> List[List[torch.Tensor]]:
        # 为每个客户端返回全局模型的部分参数
        upload_params = []
        for _ in range(self.num_clients):
            client_params = []
            global_state_dict = self._model.state_dict()
            for name, param in global_state_dict.items():
                if "fc" in name:
                    client_params.append(param)
            upload_params.append(client_params)
        return upload_params