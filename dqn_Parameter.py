class dqn_Parameter:
    #####################  hyper parameters  ####################
    memory_size = 500
    replace_target_iter = 200
    batch_size = 32
    learning_rate = 0.01
    OUTPUT_GRAPH = False
    step_size = 0.1
    q_table = None
    state = 1
    action = 1
    reward = 1
    gamma = 0.1
