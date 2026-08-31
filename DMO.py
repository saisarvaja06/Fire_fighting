import time

import numpy as np


def roulette_wheel_selection(P):
    r = np.random.rand()
    c = np.cumsum(P)
    idx = np.where(r <= c)[0]
    return idx[0] if len(idx) > 0 else len(P) - 1


def DMO(position, F_obj, VarMin, VarMax, MaxIt):
    nPop, nVar = position.shape[0], position.shape[1]
    VarSize = (1, nVar)
    nBabysitter = 3
    nAlphaGroup = nPop - nBabysitter
    nScout = nAlphaGroup
    L = round(0.6 * nVar * nBabysitter)
    peep = 2
    BestFit = float('inf')
    BestSol = np.zeros((nVar, 1))
    pop = []
    BestSol = {"Position": None, "Cost": np.inf}
    tau = np.inf
    sm = np.full(nAlphaGroup, np.inf)

    for _ in range(nAlphaGroup):
        cost = F_obj(position)
        pop.append({"Position": position, "Cost": cost})
        if cost <= BestSol["Cost"]:
            BestSol = {"Position": position.copy(), "Cost": cost}

    C = np.zeros(nAlphaGroup)
    BestCost = np.zeros(MaxIt)
    Convergence_curve = np.zeros((MaxIt, 1))

    t = 0
    ct = time.time()
    # Main loop
    for it in range(MaxIt):
        # Alpha group fitness
        F = np.zeros(nAlphaGroup)
        MeanCost = np.mean([p["Cost"] for p in pop])
        for i in range(nAlphaGroup):
            F[i] = np.exp(-pop[i]["Cost"] / MeanCost)
        P = F / np.sum(F)

        # Foraging led by Alpha female
        for m in range(nAlphaGroup):
            i = roulette_wheel_selection(P)
            K = [idx for idx in range(nAlphaGroup) if idx != i]
            k = np.random.choice(K)
            phi = (peep / 2) * np.random.uniform(-1, 1, VarSize)

            new_position = pop[i]["Position"] + phi * (pop[i]["Position"] - pop[k]["Position"])
            new_cost = F_obj(new_position)

            if new_cost <= pop[i]["Cost"]:
                pop[i] = {"Position": new_position, "Cost": new_cost}
            else:
                C[i] += 1

        # Scout group
        for i in range(nScout):
            K = [idx for idx in range(nAlphaGroup) if idx != i]
            k = np.random.choice(K)
            phi = (peep / 2) * np.random.uniform(-1, 1, VarSize)

            new_position = pop[i]["Position"] + phi * (pop[i]["Position"] - pop[k]["Position"])
            new_cost = F_obj(new_position)

            sm[i] = (new_cost - pop[i]["Cost"]) / max(new_cost, pop[i]["Cost"])

            if new_cost <= pop[i]["Cost"]:
                pop[i] = {"Position": new_position, "Cost": new_cost}
            else:
                C[i] += 1

        # Babysitters
        for i in range(nBabysitter):
            if C[i] >= L:
                new_position = np.random.uniform(VarMin, VarMax, VarSize)
                pop[i] = {"Position": new_position, "Cost": F_obj(new_position)}
                C[i] = 0

        # Update best solution
        for i in range(nAlphaGroup):
            if pop[i]["Cost"] <= BestSol["Cost"]:
                BestSol = {"Position": pop[i]["Position"].copy(), "Cost": pop[i]["Cost"]}

        # Next Mongoose Position
        newtau = np.mean(sm)
        CF = (1 - (it + 1) / MaxIt) ** (2 * (it + 1) / MaxIt)
        for i in range(nScout):
            M = (pop[i]["Position"] * sm[i]) / pop[i]["Position"]
            phi = (peep / 2) * np.random.uniform(-1, 1, VarSize)
            if newtau > tau:
                new_position = pop[i]["Position"] - CF * phi * np.random.rand(*VarSize) * (pop[i]["Position"] - M)
            else:
                new_position = pop[i]["Position"] + CF * phi * np.random.rand(*VarSize) * (pop[i]["Position"] - M)
            tau = newtau
            new_cost = F_obj(new_position)
            if new_cost <= pop[i]["Cost"]:
                pop[i] = {"Position": new_position, "Cost": new_cost}

        # Update best solution
        for i in range(nAlphaGroup):
            if pop[i]["Cost"] <= BestSol["Cost"]:
                BestSol = {"Position": pop[i]["Position"].copy(), "Cost": pop[i]["Cost"]}

        BestCost[it] = BestSol["Cost"]
        Convergence_curve[t] = BestFit
        t = t + 1
    BestFit = Convergence_curve[MaxIt - 1][0]
    ct = time.time() - ct
    return BestFit, BestCost, BestSol, ct
