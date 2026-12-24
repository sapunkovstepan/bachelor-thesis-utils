import matplotlib.pyplot as plt


def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 105, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.22,
        "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })
