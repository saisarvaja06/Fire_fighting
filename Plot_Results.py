import matplotlib.colors as mcolors
import numpy as np
import warnings
from matplotlib.markers import MarkerStyle
from prettytable import PrettyTable
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.patches import Patch
from matplotlib import pylab

warnings.filterwarnings('ignore')

Configurations = [1, 2, 3, 4, 5]


def Statistical(data):
    Min = np.min(data)
    Max = np.max(data)
    Mean = np.mean(data)
    Median = np.median(data)
    Std = np.std(data)
    return np.asarray([Min, Max, Mean, Median, Std])


def plotConv():
    # matplotlib.use('TkAgg')
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['TERMS', 'DMO', 'ABOA', 'QSO', 'TBA', 'Proposed']
    Terms = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    for i in range(5):
        Conv_Graph = np.zeros((len(Algorithm) - 1, len(Terms)))
        for j in range(len(Algorithm) - 1):  # for 5 algms
            Conv_Graph[j, :] = Statistical(Fitness[i, j, :])

        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
        print('-------------------------------------Configurations - ' + str(Configurations[
                                                                                 i]) + ' ' + 'Statistical Analysis  ',
              '--------------------------------------------------')
        print(Table)

        length = np.arange(Fitness.shape[2])
        fig = plt.figure()
        Conv_Graph = Fitness[i]
        fig.canvas.manager.set_window_title('Convergence Curve')
        plt.plot(length, Conv_Graph[0, :], color='r', linewidth=3, marker='*', markerfacecolor='red',
                 markersize=12, label=Algorithm[1])
        plt.plot(length, Conv_Graph[1, :], color='g', linewidth=3, marker='*', markerfacecolor='green',
                 markersize=12, label=Algorithm[2])
        plt.plot(length, Conv_Graph[2, :], color='b', linewidth=3, marker='*', markerfacecolor='blue',
                 markersize=12, label=Algorithm[3])
        plt.plot(length, Conv_Graph[3, :], color='m', linewidth=3, marker='*', markerfacecolor='magenta',
                 markersize=12, label=Algorithm[4])
        plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black',
                 markersize=12, label=Algorithm[5])
        plt.xlabel('No. of Iteration', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.ylabel('Cost Function', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.xticks(fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.yticks(fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.legend(loc=1, prop={'weight': 'bold', 'size': 12})
        plt.savefig("./Results/Conv_%s.png" % (i + 1))
        plt.show()


def Plots_Results():
    eval = np.load('Evaluate_all.npy', allow_pickle=True)
    Terms = ['Flow Rate Availability (%)', 'Failure Tolerance (%)', 'Time To Recover (ms)', 'Water Delivery Time (ms)',
             'System Activation Delay (S)', 'Coverage Response Time (ms)', 'Operating Cost ($)', 'Maintenance Cost ($)',
             'Demand Satisfaction Ratio (%)']
    Graph_Terms = [0, 1, 2, 3, 4, 5, 6, 7, 8]

    Algorithm = ['DMO', 'ABOA', 'QSO', 'TBA', 'Proposed']
    Classifier = ['DRL', 'DNN', 'DQN', 'DRL-CA ', 'Proposed']
    Kfold = [1, 2, 3, 4, 5]
    for j in range(len(Graph_Terms)):
        Graph = np.zeros(eval.shape[0:2])
        for k in range(eval.shape[0]):
            for l in range(eval.shape[1]):
                Graph[k, l] = eval[k, l, Graph_Terms[j]]

        nos = len(Kfold)
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_axes([0.15, 0.19, 0.8, 0.7])
        fig.canvas.manager.set_window_title(Terms[j] + ' Algorithm Comparison of Configuration')
        term_max = np.max(Graph)  # Calculate once per metric
        cap_height = term_max * 0.05
        X = np.arange(len(Kfold))
        width = 0.18
        colos = ['darkmagenta', 'darkorange', 'darkslateblue', '#80B918', 'k']
        bars = []
        bars.append(ax.bar(X + 0.00, np.maximum(Graph[:, 0] - cap_height, 0), width=width, color='darkmagenta',
                           label=Algorithm[0]))
        bars.append(ax.bar(X + 0.18, np.maximum(Graph[:, 1] - cap_height, 0), width=width, color='darkorange',
                           label=Algorithm[1]))
        bars.append(ax.bar(X + 0.36, np.maximum(Graph[:, 2] - cap_height, 0), width=width, color='darkslateblue',
                           label=Algorithm[2]))
        bars.append(ax.bar(X + 0.54, np.maximum(Graph[:, 3] - cap_height, 0), width=width, color='#80B918',
                           label=Algorithm[3]))
        bars.append(ax.bar(X + 0.72, np.maximum(Graph[:, 4] - cap_height, 0), width=width, color='black',
                           label=Algorithm[4]))
        plt.xticks(X + 0.40, ['1', '2', '3', '4', '5'], fontname="Arial",
                   fontsize=14,
                   fontweight='bold', color='#14213d')
        plt.xlabel('Configuration', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.yticks(fontname="Arial", fontsize=14, fontweight='bold', color='#14213d')
        dot_markers = [plt.Line2D([2], [2], marker='s', color='w', markerfacecolor=color, markersize=10) for
                       color
                       in colos]
        plt.legend(dot_markers, Algorithm, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=9,
                   frameon=False,
                   ncol=3, prop={'weight': 'bold', 'size': 12})
        for group in bars:
            for bar in group:
                x = bar.get_x()
                w = bar.get_width()
                h = bar.get_height()
                color = bar.get_facecolor()
                max = np.max(Graph)
                triangle = [
                    (x, h),  # left top of bar
                    (x + w, h),  # right top
                    (x + w / 2, h + w * max / 3.9)  # taller triangle point
                ]
                poly = Polygon(triangle, closed=True, color=color)
                ax.add_patch(poly)

        ax.set_ylim(0, max * 1.3)
        path = "./Results/%s_Beam_Alg_bar.png" % (Terms[Graph_Terms[j]])
        plt.savefig(path)
        plt.show()

        colors = ['#8f2d56', '#b388eb', '#219ebc', '#f77f00', '#8ac926']
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_axes([0.15, 0.19, 0.8, 0.7])
        fig.canvas.manager.set_window_title(Terms[j] + ' Method Comparison of Configuration')
        term_max = np.max(Graph)  # Calculate once per metric
        cap_height = term_max * 0.05
        X = np.arange(len(Kfold))
        width = 0.18
        bars = []
        bars.append(ax.bar(X + 0.00, np.maximum(Graph[:, 5] - cap_height, 0), width=width, color=colors[0],
                           label=Classifier[0]))
        bars.append(ax.bar(X + 0.18, np.maximum(Graph[:, 6] - cap_height, 0), width=width, color=colors[1],
                           label=Classifier[1]))
        bars.append(ax.bar(X + 0.36, np.maximum(Graph[:, 7] - cap_height, 0), width=width, color=colors[2],
                           label=Classifier[2]))
        bars.append(ax.bar(X + 0.54, np.maximum(Graph[:, 8] - cap_height, 0), width=width, color=colors[3],
                           label=Classifier[3]))
        bars.append(ax.bar(X + 0.72, np.maximum(Graph[:, 4] - cap_height, 0), width=width, color=colors[4],
                           label=Classifier[4]))
        plt.xticks(X + 0.40, ['1', '2', '3', '4', '5'], fontname="Arial",
                   fontsize=14,
                   fontweight='bold', color='#14213d')
        plt.xlabel('Configuration', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.yticks(fontname="Arial", fontsize=14, fontweight='bold', color='#14213d')
        dot_markers = [plt.Line2D([2], [2], marker='s', color='w', markerfacecolor=color, markersize=10) for
                       color
                       in colors]
        plt.legend(dot_markers, Classifier, loc='upper center', bbox_to_anchor=(0.5, 1.15), fontsize=9,
                   frameon=False,
                   ncol=3, prop={'weight': 'bold', 'size': 12})
        for group in bars:
            for bar in group:
                x = bar.get_x()
                w = bar.get_width()
                h = bar.get_height()
                color = bar.get_facecolor()
                max = np.max(Graph)
                triangle = [
                    (x, h),  # left top of bar
                    (x + w, h),  # right top
                    (x + w / 2, h + w * max / 3.9)  # taller triangle point
                ]
                poly = Polygon(triangle, closed=True, color=color)
                ax.add_patch(poly)

        ax.set_ylim(0, max * 1.3)
        path = "./Results/%s_Beam_Mod_bar.png" % (Terms[Graph_Terms[j]])
        plt.savefig(path)
        plt.show()


def Table():
    eval = np.load('Evaluate.npy', allow_pickle=True)
    Terms = ['Flow Rate Availability (%)', 'Failure Tolerance (%)', 'Time To Recover (ms)', 'Water Delivery Time (ms)',
             'System Activation Delay (S)', 'Coverage Response Time (ms)', 'Operating Cost ($)', 'Maintenance Cost ($)',
             'Demand Satisfaction Ratio (%)']
    Algorithm = ['State Size', 'DMO', 'ABOA', 'QSO', 'TBA', 'Proposed']
    Classifier = ['State Size', 'DRL', 'DNN', 'DQN', 'DRL-CA ', 'Proposed']
    Graph_Terms = np.array([0, 1, 3, 4, 5, 6, 7, 8]).astype(int)
    Table_Terms = [0, 1, 3, 4, 5, 6, 7, 8]
    table_terms = [Terms[i] for i in Table_Terms]
    Vary_state_size = [15, 30, 45, 60, 75]
    for k in range(len(Table_Terms)):
        value = eval[:, :, :]
        Table = PrettyTable()
        Table.add_column(Algorithm[0], Vary_state_size)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[:, j, Graph_Terms[k]])
        print('------------------------------ ', table_terms[k], '- Algorithm Comparison',
              '----------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Vary_state_size)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[:, len(Algorithm) + j - 1, Graph_Terms[k]])
        print('----------------------------', table_terms[k], '- Classifier Comparison',
              '----------------------------------')
        print(Table)


def plot_Rew_results():
    Vary_No_of_Statesize = [15, 30, 45, 60, 75]
    Algorithms = ['DRL', 'DNN', 'DQN', 'DRL-CA ', 'Proposed']
    Fitness = np.load('Agent_Rewards.npy', allow_pickle=True)
    Maximum_Rewards = np.load('TDMA_Rewards.npy', allow_pickle=True)
    for n in range(len(Vary_No_of_Statesize)):
        fitness = Fitness[n]
        Rewards = Maximum_Rewards[n]

        X = np.arange(fitness.shape[1])
        fig = plt.figure()
        fig.canvas.manager.set_window_title('Reward Curve')
        plt.plot(X, Rewards[0, :], color='r', linewidth=3, marker='*', markerfacecolor='r', markersize=16,
                 label=Algorithms[0])
        plt.plot(X, Rewards[1, :], color='g', linewidth=3, marker='*', markerfacecolor='g', markersize=16,
                 label=Algorithms[1])
        plt.plot(X, Rewards[2, :], color='b', linewidth=3, marker='*', markerfacecolor='b', markersize=16,
                 label=Algorithms[2])
        plt.plot(X, Rewards[3, :], color='m', linewidth=3, marker='*', markerfacecolor='m', markersize=16,
                 label=Algorithms[3])
        plt.plot(X, Rewards[5, :], color='k', linewidth=3, marker='*', markerfacecolor='k', markersize=16,
                 label=Algorithms[4])
        plt.xlabel('Episodes', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.ylabel('Rewards', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.xticks(fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.yticks(fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.legend(loc=4, prop={'weight': 'bold', 'size': 12})
        path = "./Results/Reward_%s.png" % (n + 1)
        plt.savefig(path)
        plt.show()


def plot_Penalty():
    Fitness = np.load('Penalty.npy', allow_pickle=True)
    Algorithm = ['TERMS', 'DRL', 'DNN', 'DQN', 'DRL-CA ', 'Proposed']
    for i in range(5):
        length = np.arange(70)
        Conv_Graph = Fitness[i]
        fig = plt.figure()
        fig.canvas.manager.set_window_title('Penalty Curve')
        plt.plot(length, Conv_Graph[0, :], color='#31572c', linewidth=3, marker='*', markerfacecolor='#31572c',
                 markersize=12, label=Algorithm[1])
        plt.plot(length, Conv_Graph[1, :], color='#233d4d', linewidth=3, marker='*', markerfacecolor='#233d4d',
                 markersize=12, label=Algorithm[2])
        plt.plot(length, Conv_Graph[2, :], color='#4f000b', linewidth=3, marker='*', markerfacecolor='#4f000b',
                 markersize=12, label=Algorithm[3])
        plt.plot(length, Conv_Graph[3, :], color='#a53860', linewidth=3, marker='*', markerfacecolor='#a53860',
                 markersize=12, label=Algorithm[4])
        plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black',
                 markersize=12, label=Algorithm[5])
        sx = [0, 10, 20, 30, 40, 50, 60, 70]
        plt.xticks(sx, ['0.0', '2.5', '5.0', '7.5', '10.0', '12.5', '15.0', '17.5'])
        plt.ylabel('Penalty', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.xlabel('Episodes', fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.xticks(fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.yticks(fontname="Arial", fontsize=14, fontweight='bold', color='k')
        plt.legend(loc=1, prop={'weight': 'bold', 'size': 12})
        plt.savefig("./Results/Penalty_%s.png" % (i + 1))
        plt.show()


def Plot_Proposed_Results():
    eval = np.load('Eval_all.npy', allow_pickle=True)
    Terms = ['Flow Rate Availability (%)', 'Failure Tolerance (%)', 'Time To Recover (ms)', 'Water Delivery Time (ms)',
             'System Activation Delay (S)', 'Coverage Response Time (ms)', 'Operating Cost ($)', 'Maintenance Cost ($)',
             'Demand Satisfaction Ratio (%)']
    Graph_Terms = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    Algorithm = ['DMO', 'ABOA', 'QSO', 'TBA', 'Proposed']
    Classifier = ['DRL', 'DNN', 'DQN', 'DRL-CA ', 'Proposed']
    Kfold = [1, 2, 3, 4, 5]
    for j in range(len(Graph_Terms)):
        Graph = np.zeros(eval.shape[0:2])
        for k in range(eval.shape[0]):
            for l in range(eval.shape[1]):
                Graph[k, l] = eval[k, l, Graph_Terms[j]]

        fig = plt.figure()
        ax = fig.add_axes([0.16, 0.13, 0.7, 0.7])
        fig.canvas.manager.set_window_title('Proposed vs Learning Percentage')
        X = np.arange(len(Kfold) - 4)
        plt.bar(X + 0.00, Graph[0, 4], color='red', edgecolor='w', linewidth=2, width=0.15,
                label=Algorithm[0])
        plt.bar(X + 0.15, Graph[1, 4], color='#f77f00', edgecolor='w', linewidth=2, width=0.15,
                label=Algorithm[1])
        plt.bar(X + 0.30, Graph[2, 4], color='#ffbe0b', edgecolor='w', linewidth=2, width=0.15,
                label=Algorithm[2])
        plt.bar(X + 0.45, Graph[3, 4], color='#5c8001', edgecolor='w', linewidth=2, width=0.15,
                label=Algorithm[3])
        plt.bar(X + 0.60, Graph[4, 4], color='k', edgecolor='w', linewidth=2, width=0.15,
                label=Algorithm[4])
        name = [0.0, 0.15, 0.3, 0.45, 0.6]
        plt.xticks(name, ['0.11', '0.22', '0.33', '0.44', '0.55'], fontsize=14,
                   fontname="Arial",
                   fontweight='bold', color='k')
        plt.xlabel('Learning Rate', fontname="Arial", fontsize=16, fontweight='bold', color='#14213d')
        plt.ylabel(Terms[Graph_Terms[j]], fontsize=16, fontname="Arial", fontweight='bold', color='k')
        plt.yticks(fontname="Arial", fontsize=14, fontweight='bold', color='#35530a')
        # Remove axes outline
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        plt.gca().spines['left'].set_visible(True)
        plt.gca().spines['bottom'].set_visible(True)
        plt.tight_layout()
        path = "./Results/%s_Prop_bar.png" % (Terms[Graph_Terms[j]])
        plt.savefig(path)
        plt.show()


if __name__ == '__main__':
    plotConv()
    Plots_Results()
    Table()
    plot_Rew_results()
    plot_Penalty()
    Plot_Proposed_Results()
