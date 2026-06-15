"""Federated-teal: A Flower / PyTorch app."""

from typing import List, Tuple
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig, Driver, LegacyContext

from flwr.server.strategy import FedAvg


import sys
print('server')
#print(sys.path)
sys.path.append('./federated_teal')

""" from federated_teal.lib.teal_helper import get_args_and_problems
from federated_teal.task import Net, get_weights """
from federated_teal.task import  get_weights 
from lib.teal_env import TealEnv
from lib.teal_actor import TealActor
from lib.teal_model import Teal
from lib.teal_helper import get_args_and_problems, print_, PATH_FORM_HYPERPARAMS
from flwr.server.workflow import SecAggPlusWorkflow,DefaultWorkflow
import torch


SEC_AGG= True

def weighted_average(metrics):
    # Multiply accuracy of each client by number of examples used
    print(f"METRICSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS{metrics}")

    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    """ rewards = [num_examples * m["reward"] for num_examples, m in metrics] """
    

    # Aggregate and return custom metric (weighted average)
    """ return {"accuracy": sum(accuracies) / sum(examples),"rewards": sum(rewards)/sum(examples)} """
    return {"accuracy": sum(accuracies) / sum(examples)}

OUTPUT_CSV_TEMPLATE = "teal-server-{}-{}.csv"
MODEL_DIR = "teal-models"


""" def server_fn(context: Context):
    # Read from config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]

    # Initialize model parameters
    #ndarrays = get_weights(Net())
    #parameters = ndarrays_to_parameters(ndarrays)

    args, output_csv, problems = get_args_and_problems(OUTPUT_CSV_TEMPLATE,partition_id=0)

    

    local_epochs = context.run_config["local-epochs"]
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
    num_epoch = args.epochs
    batch_size = args.bsz
    num_sample = args.samples
    num_admm_step = 0
    # testing hyper-parameters
    num_failure = args.failures

    # ========== init teal env, actor, model
    teal_env = TealEnv(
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
    teal_actor = TealActor(
            teal_env=teal_env,
            num_layer=num_layer,
            model_dir=MODEL_DIR,
            model_save=model_save,
            device=device)
    teal = Teal(
        teal_env=teal_env,
        teal_actor=teal_actor,
        lr=lr,
        early_stop=early_stop)
    teal.output_csv = output_csv

    print('initialized server!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')

    
    ndarrays = get_weights(teal_actor)
    parameters = ndarrays_to_parameters(ndarrays)
    #print('weights!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
    #print(parameters)

    # Define strategy
    strategy = FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average
    )
    config = ServerConfig(num_rounds=num_rounds)
    
    return ServerAppComponents(strategy=strategy, config=config)

# Create ServerApp
app = ServerApp(server_fn=server_fn) """
app= ServerApp()


@app.main()
def main(driver: Driver, context: Context) -> None:


    # Get initial parameters
     # Read from config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]

    # Initialize model parameters
    #ndarrays = get_weights(Net())
    #parameters = ndarrays_to_parameters(ndarrays)

    args, output_csv, problems = get_args_and_problems(OUTPUT_CSV_TEMPLATE,partition_id=0)

    

    local_epochs = context.run_config["local-epochs"]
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
    num_epoch = args.epochs
    batch_size = args.bsz
    num_sample = args.samples
    num_admm_step = 0
    # testing hyper-parameters
    num_failure = args.failures

    # ========== init teal env, actor, model
    teal_env = TealEnv(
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
    teal_actor = TealActor(
            teal_env=teal_env,
            num_layer=num_layer,
            model_dir=MODEL_DIR,
            model_save=model_save,
            device=device)
    teal = Teal(
        teal_env=teal_env,
        teal_actor=teal_actor,
        lr=lr,
        early_stop=early_stop)
    teal.output_csv = output_csv

    print('initialized server!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')

    
    ndarrays = get_weights(teal_actor)
    parameters = ndarrays_to_parameters(ndarrays)
    #print('weights!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
    #print(parameters)
  

    # Define strategy
    strategy = FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average
    )
    

    # Construct the LegacyContext
    num_rounds = context.run_config["num-server-rounds"]
    context = LegacyContext(
        context=context,
        config=ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )

    # Create fit workflow
    # For further information, please see:
    # https://flower.ai/docs/framework/ref-api/flwr.server.workflow.SecAggPlusWorkflow.html
    
    fit_workflow = SecAggPlusWorkflow(
        num_shares=context.run_config["num-shares"],
        reconstruction_threshold=context.run_config["reconstruction-treshold"],
        max_weight=context.run_config["max-weight"],
    )

    # Create the workflow
    workflow = DefaultWorkflow(fit_workflow=fit_workflow)

    # Execute
    workflow(driver, context)
