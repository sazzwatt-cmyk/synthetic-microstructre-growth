import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display, clear_output
import ipywidgets as widgets
import colorsys

# ================= UI =================
GRID = 120
INITIAL_N = 15

seed_count = widgets.IntSlider(
    value=INITIAL_N, min=5, max=30, description='Seeds'
)

rand_val = widgets.IntSlider(
    value=3, min=1, max=100, description='Layout Seed'
)

run_btn = widgets.Button(
    description="Run True Elliptical Growth",
    button_style='success',
    layout={'width': '98%'}
)

slider_box = widgets.Box(layout=widgets.Layout(
    flex_flow='row wrap',
    max_height='220px',
    overflow='scroll',
    border='1px solid #ccc'
))

def make_sliders(n):
    return [
        widgets.FloatSlider(
            value=1.0, min=0.4, max=3.0, step=0.1,
            description=f'ID {i}',
            layout={'width': '170px'}
        ) for i in range(n)
    ]

slider_box.children = make_sliders(INITIAL_N)

seed_count.observe(
    lambda c: setattr(slider_box, 'children', make_sliders(c['new'])),
    names='value'
)

display(widgets.VBox([
    widgets.HTML("<h3>True Elliptical Grain Growth (No Leakage)</h3>"),
    widgets.HBox([seed_count, rand_val]),
    slider_box,
    run_btn
]))

out = widgets.Output()
display(out)

# ================= ENGINE =================
def run_sim(b):
    with out:
        clear_output(wait=True)

        N = seed_count.value
        rng = np.random.default_rng(rand_val.value)
        speeds = np.array([s.value for s in slider_box.children])

        ys = rng.integers(10, GRID-10, N)
        xs = rng.integers(10, GRID-10, N)
        thetas = rng.uniform(0, np.pi, N)

        colors = np.array([
            colorsys.hls_to_rgb(i/N, 0.6, 0.8)
            for i in range(N)
        ])

        A_AXIS, B_AXIS = 3.0, 0.8
        yy, xx = np.indices((GRID, GRID))

        # -------- analytical arrival times --------
        arrival = np.zeros((N, GRID, GRID))
        for i in range(N):
            dx, dy = xx - xs[i], yy - ys[i]
            c, s = np.cos(thetas[i]), np.sin(thetas[i])
            xp =  dx*c + dy*s
            yp = -dx*s + dy*c
            arrival[i] = np.sqrt((xp/A_AXIS)**2 + (yp/B_AXIS)**2) / speeds[i]

        # -------- hard impingement --------
        order = np.argsort(arrival, axis=0)
        t1 = arrival[order[0], np.arange(GRID)[:, None], np.arange(GRID)]
        t2 = arrival[order[1], np.arange(GRID)[:, None], np.arange(GRID)]

        owner = order[0].copy()
        blocked = (t2 - t1) < 0.12
        owner[blocked] = -1

        time = t1.copy()
        time[blocked] = np.inf

        # -------- animation --------
        Tmax = np.percentile(time[np.isfinite(time)], 95)
        frames = 160

        fig, ax = plt.subplots(figsize=(6,6))
        img = np.zeros((GRID, GRID, 3))
        im = ax.imshow(img, origin='lower', interpolation='bilinear')
        ax.axis('off')

        def update(frame):
            img[:] = 0.05
            t = frame / frames * Tmax
            for i in range(N):
                img[(owner == i) & (time <= t)] = colors[i]
            img[(owner == -1) & (time <= t)] = 0.0
            im.set_data(img)
            return [im]

        ani = FuncAnimation(fig, update, frames=frames, interval=40, blit=True)
        plt.close(fig)
        display(HTML(ani.to_jshtml()))

run_btn.on_click(run_sim)
