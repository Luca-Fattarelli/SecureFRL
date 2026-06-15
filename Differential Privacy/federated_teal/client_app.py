"""Federated-teal: A Flower / PyTorch app."""

import torch
from flwr.client import NumPyClient, ClientApp
from flwr.client.mod import LocalDpMod
from flwr.common import Context
from federated_teal.task import (
    Net,
    load_data,
    get_weights,
    set_weights,
    train,
    test,
)

import os
import sys


#print(sys.path)
sys.path.append('./federated_teal')
from lib.teal_env import TealEnv
from lib.teal_actor import TealActor
from lib.teal_model import Teal
from lib.teal_helper import get_args_and_problems, print_, PATH_FORM_HYPERPARAMS

TOP_DIR = "teal-logs"
MODEL_DIR = "teal-models"
HEADERS = [
    "problem",
    "num_nodes",
    "num_edges",
    "traffic_seed",
    "scale_factor",
    "tm_model",
    "total_demand",
    "algo",
    "num_paths",
    "edge_disjoint",
    "dist_metric",
    "objective",
    "obj_val",
    "runtime",
]


OUTPUT_CSV_TEMPLATE = "teal-{}-{}.csv"


# Define Flower Client and client_fn
class FlowerClient(NumPyClient):
    """def __init__(self, net, trainloader, valloader, local_epochs):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = local_epochs
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)"""
    def __init__(self,local_epochs,args,problems,output_csv):
        # Teal initialization
        #args, output_csv, problems = get_args_and_problems(OUTPUT_CSV_TEMPLATE)
        

        num_path, edge_disjoint, dist_metric = PATH_FORM_HYPERPARAMS
        obj, topo = args.obj, args.topo
        model_save = args.model_save
        device = torch.device(
            f"cuda:{args.devid}" if torch.cuda.is_available() else "cpu")
        
        train_size = [args.slice_train_start, args.slice_train_stop]
        val_size = [args.slice_val_start, args.slice_val_stop]
        test_size = [args.slice_test_start, args.slice_test_stop]
        # actor hyper-parameters
        num_layer = args.layers
        rho = args.rho
        # training hyper-parameters
        lr = args.lr
        early_stop = args.early_stop
        self.num_epoch =local_epochs
        self.batch_size = args.bsz
        self.num_sample = args.samples
        num_admm_step = 0
        # testing hyper-parameters
        num_failure = args.failures

        # ========== init teal env, actor, model
        self.teal_env = TealEnv(
            obj=obj,
            topo=topo,
            problems=problems,
            num_path=num_path,
            edge_disjoint=edge_disjoint,
            dist_metric=dist_metric,
            rho=rho,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            num_failure=num_failure,
            device=device)
        self.teal_actor = TealActor(
                teal_env=self.teal_env,
                num_layer=num_layer,
                model_dir=MODEL_DIR,
                model_save=model_save,
                device=device)
        self.teal = Teal(
            teal_env=self.teal_env,
            teal_actor=self.teal_actor,
            lr=lr,
            early_stop=early_stop)
        self.local_epochs = local_epochs
        self.teal.output_csv = output_csv
        print('initialized!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
        

    def fit(self, parameters, config):
        set_weights(self.teal.actor, parameters)
        """train_loss = train(
            self.net,
            self.trainloader,
            self.local_epochs,
            self.device,
        )
        return get_weights(self.net), len(self.trainloader.dataset), {"train_loss": train_loss}"""
        reward= self.teal.train(num_epoch=self.num_epoch,
                        batch_size=self.batch_size,
                        num_sample=self.num_sample)
        return get_weights(self.teal_actor),56,{'reward': reward}

    def evaluate(self, parameters, config):
        #print("Evaluate parameterss!!!")
        #print(parameters)
        set_weights(self.teal.actor, parameters)
        #print("UPDATED WEIGHTS??????")
        #print(get_weights(self.teal_actor))
        reward, acc = test(self.teal)
        with open('output.txt','a') as f:
        	f.write(f'reward and objjjjjjjjjjjjjjjjjjjjjjjjjjjj:{self.teal_env.topo};{reward};{acc}')
        #print(f'reward and objjjjjjjjjjjjjjjjjjjjjjjjjjjj:{self.teal_env.topo};{reward};{acc}')
        #
        # print(reward, acc)
        #loss, accuracy = test(self.net, self.valloader, self.device)
        return reward.item(),22, {"accuracy": acc}


def client_fn(context: Context):
    # Load model and data
    #net = Net()
    partition_id = context.node_config["partition-id"] 
    num_partitions = context.node_config["num-partitions"]
    args, output_csv, problems = get_args_and_problems(OUTPUT_CSV_TEMPLATE,partition_id=partition_id)
    #DIVIDE PROBLEMS: 
    """ block_size = problems.len()
    beginning = block_size*partition_id
    ending = beginning + block_size
    partitioned_problems = problems[beginning:ending] """

    local_epochs = context.run_config["local-epochs"]

    # Return Client instance
    return FlowerClient(local_epochs,args,problems,output_csv).to_client()


# Flower ClientApp
local_dp_obj = LocalDpMod(10.0,0.001,5,1e-5)

app = ClientApp(client_fn, mods= [local_dp_obj])

