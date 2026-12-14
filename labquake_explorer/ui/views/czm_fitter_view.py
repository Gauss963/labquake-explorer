"""Fit a cohesive-zone (slip-weakening) rupture model to near-fault strain.

Two shared-x axes show the shear (Exy, selected gauge) and normal (Eyy,
gauge 14; the lower panel is left empty with a note when the strain block
has fewer channels) strain around one event together with the cohesive-zone
prediction.  Three draggable vertical-line pairs mark the zeroing point for
Eyy (x_min), the rupture tip (x_tip) and the zeroing point / fit end for Exy
(x_max).  ``Fit`` adjusts Gc and Xc by L-BFGS-B over the tip..max window.
Results are saved under ``event['czm_parms']`` as a dict.

With the Filter on, the parameters are fitted to the Savitzky-Golay filtered
trace and saved with ``filter_window``; reopening them turns the Filter on
again at that window.

Each sensor of a stress record is fitted on its own: the rupture reaches
every gauge at a different time, so its lines, parameters and ticked
components are its own.  Switching the gauge box keeps the sensor left
behind and shows the next one as it was last left (a sensor not fitted yet
starts from the one shown, at its own distance from the fault, with every
component ticked).  ``Save`` writes them all: ``czm_parms`` holds the sensor
shown, as before, and ``czm_parms['sensors'][<sensor>]`` every sensor.

A record in volts is turned into strain and compared with the model's
strains, as it always was.  A record already in a stress unit (``unit`` of
``Pa``, ``kPa``, ``MPa`` or ``GPa``: a recorder read through a conversion)
is compared with the model's stresses directly, in MPa on the axes.  Its
channels are grouped by sensor through their names (``<sensor>_sigma_xy``,
``_sigma_xx``, ``_sigma_yy``): the gauge box lists the sensors the record
has by name (``shear_1``, ``rosette_1``, ...: five entries for three shear
gauges and two rosettes, whatever the number of channels), three panels show the sensor's xy, xx and yy
components, and ``Fit`` adjusts Gc and Xc to all the components ticked in
the ``Fit`` boxes at once (a rosette: all three; a shear gauge: xy alone).
sigma_xx and sigma_yy change sign with the side of the fault the sensor
sits on: a negative ``y`` puts it on the other side.

Lines and levels of a stress record.  The three marker lines are named on
the plot by what they do, left to right: ``background end``, ``tip`` (the
rupture front reaches the sensor: the model's origin) and ``fit end``.  The
grey band, from the dotted ``background start`` line to ``background end``,
is the background window: the mean of each component over it is removed, so
every trace starts at 0 MPa.  The red band, ``tip`` to ``fit end``, is the
fit window of every component; the model is drawn black inside it and as a
thin dashed line outside.  The model's sigma_xx and sigma_yy are referred to
the background window.  The model's sigma_xy is zero at the residual level
behind the front, which the record does not give, so it is shifted to match
the measured trace best over the fit window.  The line under the parameters
gives the misfit over the fit window.  ``Auto`` gives a starting point: it
takes ``Cf`` from the saved arrivals, as the local speed where the
sensor sits (its two neighbours' distance over the difference of their
arrivals; ``Cf_source`` says which), else from the line Pick Arrivals fitted
or from the fronts at the record's sensors (kept to the chosen model's range), places the lines on the selected
sensor's front, derives Xc and Gc from the duration and size of the drop,
and runs the fit; on a sensor without a clear front it changes nothing.
The front is the largest drop of sigma_xy over 50 us.

The zero of the model (``Model zero`` box, stress records).  ``fit end``,
as above: the stress drops at the front to a residual level, which is the
model's zero.  ``background``: the stress only rises above its level before
the front and falls back to it, and what the record does below that level
afterwards is not the cohesive zone (the fault unloading as a whole).  Then
the model is referred to the background window like the data and never
shifted, the fit window runs from ``background end`` through ``tip`` to
``fit end``, which belongs where the trace falls back to the background,
and ``Auto`` puts the tip on the maximum above the background, ``fit end``
on that return, and fits the tip time together with Gc and Xc.  An
experiment sets its default with ``analysis['czm']['reference']``; the
choice is saved with the parameters.

``rise onset``: the record and the fit window as with ``background``, but
the model is 0 until a fitted onset (dotted line, saved as ``x_onset``) and
rises from there.  The steady solution has a long tail ahead of the tip that
a lab front does not show; held against a flat background it forces a narrow
cohesive zone that chases the last few microseconds of the peak.  Without it
the rise and the peak decide: ``Auto`` puts the tip where the record's peak
ends and it starts to fall (``SHOULDER``), and the fit adjusts Gc, Xc and the
onset with the tip held there, so the model's peak may stand above a
filtered peak.

``first drop``: the cohesive zone is read from the first drop after the
peak, not from the rise.  Behind the front a lab fault keeps losing stress
long after the cohesive zone has passed (a lasting drop the model does not
describe); the cohesive zone is the first, fast drop, which ends where the
stress pauses before falling further.  The fit window runs from
``background end``, ``DROP_BEFORE`` ahead of the peak, through ``tip`` to
``fit end`` at that pause; the samples ahead of the tip count with weight
``RISE_WEIGHT``, those behind it fully.  Each component is shifted by the
weighted mean of its misfit, so the model's zero is the level the drop
pauses at.  ``Auto`` puts the tip on the peak and ``fit end`` on the pause
(after the steepest part of the first drop, the first local maximum of the
slope that comes back at least ``PAUSE_RECOVERY`` of the way to zero, within
``PAUSE_SEARCH``), and fits Gc, Xc and the tip (within ``DROP_TIP_RANGE`` of
the peak).  Auto changes nothing when there is no pause.

Which model.  Below the Rayleigh speed the steady sub-Rayleigh solution
(:class:`~labquake_explorer.utils.cohesive_crack.CohesiveCrack`); between
the shear and longitudinal wave speeds the steady supershear solution with
the same cohesive zone (``SupershearCohesiveCrack``); between the Rayleigh
and shear speeds, and above the longitudinal speed, no steady solution
exists and no model is drawn.  The result line names the model in use.  The
``Model`` box of a stress record can fix it instead of letting it follow
``Cf``: ``sub-Rayleigh`` keeps ``Cf`` below the Rayleigh speed, ``supershear``
between the shear and longitudinal speeds (a measured speed outside the
chosen range is moved to its nearest edge, and the result line says so);
``auto`` takes ``Cf`` back from the measured speed.  An experiment sets its
default with ``analysis['czm']['model']``; the choice is saved as
``model_choice``.  A component the
record flags as not valid (``valid``, from the conversion: an input it uses
was railed) is drawn grey and left out of every fit.

The elastic medium is the class default (E, nu, C_s, C_d below) unless the
experiment gives its own: ``analysis['medium']`` with ``E_Pa`` and ``nu``
plus either the wave speeds (``vs_m_s``, ``vp_m_s``) or the density
(``rho_kg_m3``) they follow from.  When the record is in stress or the
medium is the experiment's, the saved dict also names the channel, the unit,
the medium used and the peak strength ``tau_p`` implied by Gc and Xc.
"""
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from scipy import optimize, signal

from labquake_explorer.data.settings import get_setting
from labquake_explorer.ui.actions import register_view
from labquake_explorer.ui.context import EVENT
from labquake_explorer.ui.views.base import EventView
from labquake_explorer.data.sources import (pick_waveform_block, read_arrivals, waveform_block, waveform_channels,
                                            waveform_data, waveform_time)
from labquake_explorer.utils.cohesive_crack import (CohesiveCrack, stress_to_strain, voltage_to_strain, cohesive_delta_sigmas, cohesive_gamma,
                                                    cohesive_tau_p, rayleigh_speed, rupture_regime)

STRESS_UNITS = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9}   # Pa per unit of a record stored in stress
COMPONENTS = ("xy", "xx", "yy")                                   # the panels of a stress record, top to bottom
STRESS_BOUNDS = ((1e-6, 1e9), (1e-6, 1e3))                        # Gc (J/m^2) and Xc (m) a stress record's fit may reach
COMPONENT_STYLE = {"xy": "b-", "xx": "m-", "yy": "r-"}
MODEL_STYLE = {"color": "k", "linestyle": "-", "linewidth": 1.8, "zorder": 5}   # the CZM curve, on top of the data
MODEL_OUTSIDE_STYLE = {"color": "0.35", "linestyle": "--", "linewidth": 1.0, "zorder": 4}   # ... outside the fit window
MARKER_STYLE = {"color": "g", "linestyle": "--", "alpha": 0.5}    # the three marker lines of a record in volts
# the marker lines of a stress record, left to right: name, style
LINE_ROLES = (("background end", {"color": "0.35", "linestyle": "--", "alpha": 0.9}),
              ("tip", {"color": "crimson", "linestyle": "-", "linewidth": 1.4, "alpha": 0.9}),
              ("fit end", {"color": "crimson", "linestyle": "--", "alpha": 0.9}))
STRESS_HINT = ("grey band: background, its mean is removed (drag its two edges)   |   red band: fit window, from 'tip' "
               "(the front reaches the sensor) to 'fit end'   |   black: the model, shifted to match sigma_xy inside it")
BACKGROUND_HINT = ("grey band: background, its mean is removed from the data and from the model (drag its two edges)   |   "
                   "red band: fit window, from 'background end' through 'tip' to 'fit end': put 'fit end' where the "
                   "trace falls back to the background, what lies below it is not the cohesive zone")
ONSET_HINT = ("grey band: background, its mean is removed from the record (drag its two edges)   |   red band: fit window, "
              "'background end' to 'fit end'   |   black: the model, 0 until the fitted rise onset (dotted) and rising from "
              "there to its peak at 'tip', where the record starts to fall")
# where the model's zero of sigma_xy is taken in a stress record:
#   'fit end'    the residual level behind the front, read at the fit-end line; the fit window is tip .. fit end
#   'background' the level before the front (the background window); the fit window is background end .. fit end
#   'rise onset' as 'background' for the record and the window, but the model is 0 until a fitted onset and
#                rises from there: the steady solution's long tail ahead of the tip, which a lab front does not
#                show, is left out, so the rise and the peak at the tip set the parameters
#   'first drop' the first drop after the peak, down to where it pauses: the model's zero is the level it
#                pauses at (each component shifted by its weighted mean misfit); the rise counts less
REFERENCES = ("fit end", "background", "rise onset", "first drop")
DROP_BEFORE = 30e-6                                               # 'first drop': the window starts this long before the peak
RISE_WEIGHT = 0.3                                                 # ... where the samples ahead of the tip count this much
DROP_TIP_RANGE = 10e-6                                            # ... the fit moves the tip by at most this much
PAUSE_SEARCH = 150e-6                                             # ... the pause is looked for this long after the steepest fall
PAUSE_RECOVERY = 0.25                                             # ... where the slope comes back this part of the way to 0
DROP_SMOOTHING = 25e-6                                            # ... on the trace smoothed twice (and differentiated) over this
SHOULDER = 0.95                                                   # Auto's tip: the record still this close to its peak
DROP_HINT = ("grey band: background, its mean is removed from the record (drag its two edges)   |   red band: fit window, "
             "from 'background end' (ahead of the peak, counted less) through 'tip' to 'fit end', where the first drop "
             "pauses   |   black: the model, shifted onto each trace over the window")
REFERENCE_SETTING = ("czm", "reference")                           # analysis['czm']['reference']: an experiment's default
# which cohesive-zone solution a stress record is compared with:
#   'auto'          the one that exists at Cf: sub-Rayleigh below C_R, supershear between C_s and C_d
#   'sub-Rayleigh'  the sub-Rayleigh one: Cf is kept below C_R
#   'supershear'    the supershear one: Cf is kept between C_s and C_d
MODELS = ("auto", "sub-Rayleigh", "supershear")
MODEL_SETTING = ("czm", "model")                                  # analysis['czm']['model']: an experiment's default
CLEAR_FRONT = 8.0                                                 # Auto wants a front this many times the noise
CF_LIMIT = 0.98                                                   # Auto keeps Cf this far inside a model's speed range


MEDIUM_SETTING = "medium"                                         # analysis['medium']: E_Pa, nu, vs_m_s, vp_m_s, rho_kg_m3


def experiment_medium(data) -> dict | None:
    """``{'E', 'nu', 'C_s', 'C_d'}`` from the experiment's ``analysis['medium']``,
    or None when it does not define an elastic medium: ``E_Pa`` and ``nu`` are
    needed, and either both wave speeds (``vs_m_s``, ``vp_m_s``) or the density
    ``rho_kg_m3``, from which a missing speed follows (C_s = sqrt(G / rho),
    C_d = sqrt(E (1 - nu) / (rho (1 + nu) (1 - 2 nu))))."""
    medium = get_setting(data, MEDIUM_SETTING)
    if not isinstance(medium, dict):
        return None

    def number(key):
        try:
            value = float(np.asarray(medium[key]).ravel()[0])
        except (KeyError, TypeError, ValueError, IndexError):
            return None
        return value if np.isfinite(value) and value > 0 else None

    E, nu, rho = number("E_Pa"), number("nu"), number("rho_kg_m3")
    if E is None or nu is None or nu >= 0.5:
        return None
    c_s, c_d = number("vs_m_s"), number("vp_m_s")
    if c_s is None and rho is not None:
        c_s = float(np.sqrt(E / (2 * (1 + nu)) / rho))
    if c_d is None and rho is not None:
        c_d = float(np.sqrt(E * (1 - nu) / (rho * (1 + nu) * (1 - 2 * nu))))
    if c_s is None or c_d is None:
        return None
    return {"E": E, "nu": nu, "C_s": c_s, "C_d": c_d}


@register_view("Fit Cohesive Zone Model", kinds=[EVENT], order=30)
class CZMFitterView(EventView):
    window_title = "Cohesive Zone Model Fitting"
    result_key = "czm_parms"

    # Material properties (the defaults; an experiment may give its own, see ``experiment_medium``)
    E = 51e9      # Young's modulus (Pa)
    nu = 0.25     # Poisson's ratio
    C_s = 2760    # Shear wave speed (m/s)
    C_d = 4790    # Longitudinal wave speed (m/s)

    DEFAULT_GAUGE = 6
    EYY_GAUGE = 14

    def __init__(self, app, run_idx, event_idx):
        self.filtering = False
        self.num_gauges = 0
        self.channel_names = []
        self.stress_scale = None        # Pa per unit of the record when it is stored in stress, else None (volts)
        self.medium_source = "default"  # 'default' (the class constants) or 'experiment' (analysis['medium'])
        self._opened = False            # True once the first event is shown: later events keep the channel in use
        self.sensor_states = {}         # stress records: {sensor: its parameters and lines}, of every sensor but the one shown
        self.cf_source = ""             # where Auto took Cf from (saved as Cf_source)
        self.x_onset = None             # 'rise onset' zero: the time the model starts to rise (fitted)
        self.shown_sensor = ""          # the sensor whose state the window holds
        self.x_lim_min, self.x_lim_max = -0.1, 0.1
        self.line_positions = []
        self.vlines = []
        self.vlines_twin = []
        self.vlines_other = []          # the marker lines of the panels below the second one (stress records)
        self.x_base = None              # where the background window of a stress record starts (None: the record's start)
        self.auto_note = ""             # what Auto did about Cf, kept in the result line until the event changes
        self.base_lines = []            # the dotted line at x_base, one per panel
        self.drag_base = False
        self.active_line_idx = None
        self.drag_active = False
        super().__init__(app, run_idx, event_idx)

    # ------------------------------------------------------------------ ui
    def build_ui(self):
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.strain_gauge = tk.IntVar(master=self, value=self.DEFAULT_GAUGE)
        self.filter_window = tk.IntVar(master=self, value=51)
        self.Cf = tk.DoubleVar(master=self)
        self.y = tk.DoubleVar(master=self)
        self.Xc = tk.DoubleVar(master=self)
        self.Gc = tk.DoubleVar(master=self)

        self.create_control_frame()
        self.create_matplotlib_figure()
        self.create_parameters_frame()

        self.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.canvas.mpl_connect('button_release_event', self.on_mouse_release)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)

    def create_control_frame(self):
        control_frame = ttk.Frame(self)
        control_frame.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

        # Event selection (columns 0-1)
        self.build_event_selector(control_frame, row=0, column=0)

        # Strain gauge selection
        ttk.Label(control_frame, text="Strain Gauge:").grid(row=0, column=2, padx=5, sticky="w")
        self.gauge_combobox = ttk.Combobox(control_frame, textvariable=self.strain_gauge,
                                           width=5, state="readonly")
        self.gauge_combobox.grid(row=0, column=3, padx=5, sticky="w")
        self.gauge_combobox.bind("<<ComboboxSelected>>", self.update_plot)
        self.sensor_var = tk.StringVar(master=self)        # the box's variable when it lists sensors by name
        self.channel_var = tk.StringVar(master=self)       # the selected channel's name, when the record names it
        ttk.Label(control_frame, textvariable=self.channel_var).grid(row=0, column=6, padx=5, sticky="w")

        # which components of the selected sensor Fit uses (stress records only; hidden otherwise): a row of its own
        self.fit_frame = ttk.Frame(control_frame)
        self.fit_frame.grid(row=1, column=0, columnspan=8, padx=5, pady=(4, 0), sticky="w")
        ttk.Label(self.fit_frame, text="Fit components:").pack(side=tk.LEFT, padx=2)
        self.fit_vars, self.fit_boxes = {}, {}
        for component in COMPONENTS:
            self.fit_vars[component] = tk.BooleanVar(master=self, value=True)
            self.fit_boxes[component] = ttk.Checkbutton(self.fit_frame, text=f"sigma_{component}",
                                                        variable=self.fit_vars[component], command=self.update_plot)
            self.fit_boxes[component].pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(self.fit_frame, text="Model zero:").pack(side=tk.LEFT, padx=(12, 2))
        self.reference_var = tk.StringVar(master=self, value=REFERENCES[0])   # see REFERENCES
        self.reference_box = ttk.Combobox(self.fit_frame, textvariable=self.reference_var, values=list(REFERENCES),
                                          width=11, state="readonly")
        self.reference_box.pack(side=tk.LEFT)
        self.reference_box.bind("<<ComboboxSelected>>", self.update_plot)
        ttk.Label(self.fit_frame, text="Model:").pack(side=tk.LEFT, padx=(12, 2))
        self.model_var = tk.StringVar(master=self, value=MODELS[0])           # see MODELS
        self.model_box = ttk.Combobox(self.fit_frame, textvariable=self.model_var, values=list(MODELS),
                                      width=12, state="readonly")
        self.model_box.pack(side=tk.LEFT)
        self.model_box.bind("<<ComboboxSelected>>", self.on_model_selected)
        self.fit_frame.grid_remove()

        # Filter controls
        filter_frame = ttk.Frame(control_frame)
        filter_frame.grid(row=0, column=4, padx=10, sticky="w")
        ttk.Label(filter_frame, text="Filter Window:").pack(side=tk.LEFT, padx=2)
        self.filter_spinbox = ttk.Spinbox(
            filter_frame, from_=3, to=201, increment=2, textvariable=self.filter_window,
            width=10, validate='focusout',
            validatecommand=(self.register(self.validate_filter_window), '%P'))
        self.filter_spinbox.pack(side=tk.LEFT)
        self.filter_spinbox.bind("<Return>", self.update_plot)

        self.filter_button = tk.Button(control_frame, text="Filter Off", relief="raised",
                                       command=self.toggle_filter)
        self.filter_button.grid(row=0, column=5, padx=5, sticky="w")

    def create_matplotlib_figure(self):
        self.make_figure(figsize=(10, 6), row=1, column=0, padx=5, pady=5, sticky="nsew")
        self.fig = self.figure
        self.gs = self.figure.add_gridspec(2, hspace=0.3)
        self.axs = self.gs.subplots(sharex=True)
        for ax in self.axs:
            ax.grid(True)

    def create_parameters_frame(self):
        params_frame = ttk.Frame(self)
        params_frame.grid(row=3, column=0, padx=5, pady=5, sticky="ew")

        param_configs = [
            ("Cf", self.Cf, 10),
            ("y", self.y, 1e-3),
            ("Xc", self.Xc, 1),
            ("Gc", self.Gc, 1),
        ]
        self.param_spinboxes = {}
        for label_text, var, increment in param_configs:
            frame = ttk.Frame(params_frame)
            frame.pack(side=tk.LEFT, padx=10)
            ttk.Label(frame, text=label_text).pack(side=tk.LEFT, padx=2)
            spinbox = ttk.Spinbox(frame, textvariable=var, width=10, from_=0, to=1e6, increment=increment)
            spinbox.pack(side=tk.LEFT)
            self.param_spinboxes[label_text] = spinbox

        button_frame = ttk.Frame(params_frame)
        button_frame.pack(side=tk.LEFT, padx=10)
        self.auto_button = ttk.Button(button_frame, text="Auto", command=self.auto_fit)   # stress records only
        self.update_button = ttk.Button(button_frame, text="Update", command=self.update_plot)
        self.update_button.pack(side=tk.LEFT, padx=5)
        self.fit_button = ttk.Button(button_frame, text="Fit", command=self.fit_parameters)
        self.fit_button.pack(side=tk.LEFT, padx=5)
        self.save_button = ttk.Button(button_frame, text="Save", command=self.save_parameters)
        self.save_button.pack(side=tk.LEFT, padx=5)

        self.result_var = tk.StringVar(master=self)        # stress records: the misfit over the fit window, Auto's notes
        ttk.Label(self, textvariable=self.result_var).grid(row=4, column=0, padx=10, pady=(0, 2), sticky="w")
        self.hint_var = tk.StringVar(master=self)          # stress records: what the bands and lines are
        ttk.Label(self, textvariable=self.hint_var, foreground="gray").grid(row=5, column=0, padx=10, pady=(0, 2),
                                                                            sticky="w")
        self.medium_var = tk.StringVar(master=self)        # what is compared, and the elastic medium of the model
        ttk.Label(self, textvariable=self.medium_var, foreground="gray").grid(row=6, column=0, padx=10, pady=(0, 5),
                                                                              sticky="w")

    # -------------------------------------------------------------- loading
    @staticmethod
    def strain_block(event):
        """The event's full-rate record: ``strain`` when present, else the first
        waveform block (``elsys``, ``ni``, ...); None without any."""
        if not isinstance(event, dict):
            return None
        key = pick_waveform_block(event, prefer_keys=("strain",))
        return waveform_block(event, key) if key else None

    @staticmethod
    def strain_raw(event):
        """The event's full-rate samples (2-D, >= 1 channel), else None."""
        strain = CZMFitterView.strain_block(event)
        if strain is None:
            return None
        try:
            raw = waveform_data(strain)
        except (KeyError, TypeError, ValueError):
            return None
        try:
            if np.ndim(raw) != 2 or len(raw) == 0:
                return None
        except TypeError:
            return None
        return raw

    def set_event(self, event_idx: int) -> None:
        """Switch events, but refuse (with a warning) an event without strain data.

        The check happens before ``EventView.set_event`` touches ``event_idx``,
        ``event``, the title or the combobox, so a refused switch leaves the
        view (traces, marker lines, parameters) exactly as it was.
        """
        event_idx = int(event_idx)
        try:
            candidate = self.data_manager.get_data(f"{self.run_path}/events/[{event_idx}]")
        except (KeyError, IndexError, TypeError):
            candidate = None
        if self.strain_raw(candidate) is None:
            self.refresh_event_selector()  # combobox may already show the refused index
            messagebox.showwarning(
                "No strain data",
                f"Event {event_idx} has no strain data to fit a cohesive zone model to; "
                f"staying on event {self.event_idx}.",
                parent=self,
            )
            return
        super().set_event(event_idx)

    def on_event_loaded(self):
        self._clear_vlines()

        raw = self.strain_raw(self.event)
        if raw is None:
            # first load only (set_event refuses such events): EventView.__init__
            # unregisters and destroys the half-built window before re-raising
            raise ValueError(f"{self.event_path} has no strain data (no waveform record or strain block) "
                             "to fit a cohesive zone model to")
        self.num_gauges = len(raw)
        block = self.strain_block(self.event)
        self.stress_scale = STRESS_UNITS.get(self.record_unit(block))
        names = waveform_channels(block)
        self.channel_names = names if names != [str(i) for i in range(self.num_gauges)] else []
        sensors = self.sensors()
        if sensors:                                        # the sensors the record has, by name
            self.gauge_combobox.config(textvariable=self.sensor_var, values=list(sensors),
                                       width=max(5, max(len(name) for name in sensors) + 1))
        else:                                              # the record's channels, by index
            self.gauge_combobox.config(textvariable=self.strain_gauge, width=5,
                                       values=[str(i) for i in range(self.num_gauges)])
        self.layout_axes(len(COMPONENTS) if self.stress_mode else 2)
        if self.stress_mode:
            self.fit_frame.grid()
            self.auto_button.pack(side=tk.LEFT, padx=5, before=self.update_button)
        else:
            self.fit_frame.grid_remove()
            self.auto_button.pack_forget()
        self.x_base = None
        self.auto_note = ""
        self.cf_source = ""
        self.x_onset = None
        self.hint_var.set(STRESS_HINT if self.stress_mode else "")
        self.result_var.set("")
        if self.stress_mode and not self._opened:            # the experiment's default; later events keep the choice
            wanted = get_setting(self.data_manager.data, *REFERENCE_SETTING)
            wanted = wanted.decode() if isinstance(wanted, bytes) else wanted
            self.reference_var.set(wanted if wanted in REFERENCES else REFERENCES[0])
            wanted = get_setting(self.data_manager.data, *MODEL_SETTING)
            wanted = wanted.decode() if isinstance(wanted, bytes) else wanted
            self.model_var.set(wanted if wanted in MODELS else MODELS[0])
        self.load_medium()
        default_gauge = self.default_gauge()

        params = self.event.get(self.result_key)
        if isinstance(params, (list, tuple, np.ndarray)) and np.ndim(params) == 1 and len(params) == 8:
            # legacy layout: [Cf, y, Xc, Gc, x_min, x_tip, x_lim_min, x_lim_max]
            # (a list in memory / .npz, an ndarray after an HDF5 round trip)
            params = [float(v) for v in params]
            self._set_parameters(*params[:4])
            x0, x1 = params[4], params[5]
            self.line_positions = [x0, x1, 2 * x1 - x0]
            self.x_lim_min, self.x_lim_max = params[6], params[7]
            self.strain_gauge.set(default_gauge)
        elif isinstance(params, dict):
            self.apply_state(params)
            gauge = params.get('strain_gauge')
            if not (isinstance(gauge, (int, np.integer)) and 0 <= gauge < self.num_gauges):
                self.strain_gauge.set(default_gauge)
        else:
            self._set_default_parameters()
            self.line_positions = []
            if not 0 <= self.strain_gauge.get() < self.num_gauges or (self.stress_mode and not self._opened):
                self.strain_gauge.set(default_gauge)     # a stress record opens on its first sigma_xy channel
        self.sensor_states = self.saved_sensor_states(params)
        self.show_gauge()
        self.shown_sensor = self.selected_sensor()
        self.sensor_states.pop(self.shown_sensor, None)
        self._opened = True

        self.axs[0].set_xlim(self.x_lim_min, self.x_lim_max)
        self.update_plot()

    def apply_state(self, params) -> None:
        """Show a saved parameter dict: parameters, lines, view, channel, ticked
        components, background start, model zero and model choice."""
        self._set_parameters(params['Cf'], params['y'], params['Xc'], params['Gc'])
        self.line_positions = [float(params['x_min']), float(params['x_tip']), float(params['x_max'])]
        self.x_lim_min, self.x_lim_max = float(params['x_lim_min']), float(params['x_lim_max'])
        gauge = params.get('strain_gauge')
        if isinstance(gauge, (int, np.integer)) and 0 <= gauge < self.num_gauges:
            self.strain_gauge.set(int(gauge))
        chosen = params.get('fit_components')
        if chosen is not None:
            chosen = {c.decode() if isinstance(c, bytes) else str(c) for c in np.atleast_1d(chosen)}
        for component, var in self.fit_vars.items():
            var.set(chosen is None or component in chosen)
        try:
            self.x_base = float(params['x_base']) if self.stress_mode and 'x_base' in params else None
        except (TypeError, ValueError):
            self.x_base = None
        saved = params.get('reference')
        saved = saved.decode() if isinstance(saved, bytes) else saved
        if self.stress_mode and saved in REFERENCES:
            self.reference_var.set(saved)
        saved = params.get('model_choice')
        saved = saved.decode() if isinstance(saved, bytes) else saved
        if self.stress_mode and saved in MODELS:
            self.model_var.set(saved)
        source = params.get('Cf_source', "")
        self.cf_source = source.decode() if isinstance(source, bytes) else str(source)
        try:
            self.x_onset = float(params['x_onset']) if params.get('x_onset') is not None else None
        except (TypeError, ValueError):
            self.x_onset = None
        if params.get('filter_window') is not None:          # fitted to the filtered trace: show it so again
            self.filter_window.set(int(params['filter_window']))
            self.set_filtering(True)

    def saved_sensor_states(self, params) -> dict:
        """``{sensor: parameter dict}`` of every sensor the saved parameters
        hold (``sensors``; a file saved before sensors were fitted apart holds
        the one it names)."""
        if not self.stress_mode or not isinstance(params, dict):
            return {}
        known = self.sensors()
        states = params.get('sensors')
        if isinstance(states, dict):
            return {str(name): dict(state) for name, state in states.items()
                    if str(name) in known and isinstance(state, dict) and 'Cf' in state}
        sensor = params.get('sensor')
        sensor = sensor.decode() if isinstance(sensor, bytes) else sensor
        return {str(sensor): {k: v for k, v in params.items() if k != 'sensors'}} if sensor in known else {}

    def switch_sensor(self) -> None:
        """When the gauge box names another sensor than the one shown: keep the
        state of the one left behind and show the other's (see the module
        notes); nothing otherwise."""
        sensor = self.selected_sensor()
        if not sensor or sensor == self.shown_sensor:
            return
        left = self.shown_sensor
        if left:
            state = self.collect_results()                 # strain_gauge still names the sensor left behind
            state['sensor'] = left
            self.sensor_states[left] = state
        self.shown_sensor = sensor
        state = self.sensor_states.pop(sensor, None)
        if state is not None:
            self.apply_state(state)
        else:                                              # a fresh sensor: from the one shown, at its own distance
            distance = self.gauge_distance(self.sensors()[sensor])
            if distance is not None:
                self.y.set(distance)
            for var in self.fit_vars.values():
                var.set(True)
            self.cf_source = ""
        self.set_lines(self.line_positions)
        self.axs[0].set_xlim(self.x_lim_min, self.x_lim_max)
        self.auto_note = ""

    # ------------------------------------------------------- record and medium
    @staticmethod
    def record_unit(block) -> str:
        """The unit a waveform record is stored in (``'V'`` when it says nothing,
        as the PSU ``strain`` layout)."""
        unit = block.get("unit") if isinstance(block, dict) else None
        if unit is None:
            return "V"
        if isinstance(unit, bytes):
            return unit.decode(errors="replace")
        return str(np.asarray(unit).ravel()[0]) if isinstance(unit, np.ndarray) and unit.size else str(unit)

    @property
    def stress_mode(self) -> bool:
        """True when the record is stored in stress and fitted as stress."""
        return self.stress_scale is not None

    def load_medium(self) -> None:
        """Take E, nu, C_s and C_d from the experiment when it defines them
        (:func:`experiment_medium`), else restore the class defaults."""
        medium = experiment_medium(self.data_manager.data)
        cls = type(self)
        if medium is None:
            self.E, self.nu, self.C_s, self.C_d = cls.E, cls.nu, cls.C_s, cls.C_d
            self.medium_source = "default"
        else:
            self.E, self.nu, self.C_s, self.C_d = medium["E"], medium["nu"], medium["C_s"], medium["C_d"]
            self.medium_source = "experiment"
        compared = (f"stress record ({self.record_unit(self.strain_block(self.event))}) against the model's stress"
                    if self.stress_mode else "strain from the record's volts against the model's strain")
        text = (f"{compared};  medium ({self.medium_source}): E = {self.E / 1e9:.4g} GPa, "
                f"nu = {self.nu:.3g}, C_s = {self.C_s:.0f} m/s, C_d = {self.C_d:.0f} m/s")
        if self.stress_mode:
            text += (f", C_R = {rayleigh_speed(self.C_s, self.C_d):.0f} m/s (sub-Rayleigh model below C_R, "
                     f"supershear model between C_s and C_d)")
        self.medium_var.set(text)

    def channel_name(self, gauge_idx) -> str:
        """The record's name for a channel index, '' when it has none."""
        return self.channel_names[gauge_idx] if 0 <= gauge_idx < len(self.channel_names) else ""

    def sensors(self) -> dict:
        """``{sensor name: index of its sigma_xy channel}`` for a stress record
        whose channels are named by sensor (``<sensor>_sigma_xy``), in channel
        order; empty otherwise.  These are the entries of the gauge box: as
        many as the record has sensors, not channels."""
        if not self.stress_mode:
            return {}
        return {name[:-len("_sigma_xy")]: i for i, name in enumerate(self.channel_names)
                if name.endswith("_sigma_xy")}

    def show_gauge(self) -> None:
        """Make the gauge box show the selection held in ``strain_gauge``: the
        channel index, or the name of the sensor that channel belongs to (the
        first sensor when it belongs to none)."""
        sensors = self.sensors()
        if not sensors:
            self.gauge_combobox.set(self.strain_gauge.get())
            return
        xy = self.sensor_channels()["xy"]
        name = next((n for n, i in sensors.items() if i == xy), next(iter(sensors)))
        self.strain_gauge.set(sensors[name])
        self.sensor_var.set(name)

    def sync_gauge(self) -> str:
        """Make ``strain_gauge`` follow the gauge box when it lists sensors (the
        selected sensor's sigma_xy channel); returns the sensor's name, or ''."""
        sensor = self.selected_sensor()
        if sensor:
            self.strain_gauge.set(self.sensors()[sensor])
        return sensor

    def selected_sensor(self) -> str:
        """The name of the selected sensor, '' when the box lists channels."""
        name = self.sensor_var.get()
        return name if name in self.sensors() else ""

    def sensor_channels(self, gauge_idx=None) -> dict:
        """``{component: channel index}`` of the sensor a channel of a stress
        record belongs to: the channels named ``<sensor>_sigma_xy|xx|yy``.  A
        channel not named that way stands alone as ``{'xy': index}``."""
        gauge = int(self.strain_gauge.get()) if gauge_idx is None else int(gauge_idx)
        sensor, sep, component = self.channel_name(gauge).rpartition("_sigma_")
        if not sep or component not in COMPONENTS:
            return {"xy": gauge}
        found = {c: self.channel_names.index(f"{sensor}_sigma_{c}") for c in COMPONENTS
                 if f"{sensor}_sigma_{c}" in self.channel_names}
        return found if "xy" in found else {"xy": gauge}

    def channel_valid(self, channel) -> bool:
        """False when the record flags a channel as not a real measurement
        (its ``valid`` list, which a conversion passes on); True otherwise."""
        flags = self.strain_block(self.event).get("valid")
        if flags is None or channel is None:
            return True
        try:
            return bool(np.asarray(flags).ravel()[int(channel)])
        except (IndexError, TypeError, ValueError):
            return True

    def sensor_label(self) -> str:
        """What stands next to the gauge box: the channel's name; for a sensor
        of a stress record, the components it has (``xy, xx, yy``)."""
        if self.selected_sensor():
            channels = self.sensor_channels()
            return ", ".join(c if self.channel_valid(channels[c]) else f"{c} (not valid)"
                             for c in COMPONENTS if c in channels)
        return self.channel_name(int(self.strain_gauge.get()))

    def panels(self) -> list:
        """``(component, channel index or None)`` for each axes, top to bottom:
        Exy and Eyy of a record in volts; sigma_xy, sigma_xx and sigma_yy of the
        selected sensor of a stress record."""
        if self.stress_mode:
            channels = self.sensor_channels()
            return [(c, channels.get(c)) for c in COMPONENTS]
        return [("xy", int(self.strain_gauge.get())), ("yy", self.eyy_gauge())]

    def fit_components(self) -> list:
        """The components ``Fit`` compares with the model: xy alone for a record
        in volts; for a stress record, those of the sensor that are ticked and
        that the record does not flag as not valid."""
        if not self.stress_mode:
            return ["xy"]
        channels = self.sensor_channels()
        return [c for c in COMPONENTS
                if c in channels and self.fit_vars[c].get() and self.channel_valid(channels[c])]

    def layout_axes(self, n: int) -> None:
        """Give the figure ``n`` shared-x panels (2 for volts, 3 for stress),
        keeping the ones it has when the number does not change."""
        if len(self.axs) == n:
            return
        self._clear_vlines()
        self.figure.clear()
        self.gs = self.figure.add_gridspec(n, hspace=0.3)
        self.axs = self.gs.subplots(sharex=True)
        for ax in self.axs:
            ax.grid(True)

    def default_gauge(self) -> int:
        """The channel a fresh event opens on: ``DEFAULT_GAUGE`` (clipped to the
        record); for a stress record, its first ``sigma_xy`` channel when it names one."""
        if self.stress_mode:
            for i, name in enumerate(self.channel_names):
                if "sigma_xy" in name.lower():
                    return i
        return min(self.DEFAULT_GAUGE, self.num_gauges - 1)

    def gauge_distance(self, gauge_idx) -> float | None:
        """Distance of a channel's sensor from the fault (m) from the record's
        ``positions`` table (``y``, in the table's unit), or None."""
        positions = self.strain_block(self.event).get("positions")
        if not isinstance(positions, dict):
            return None
        try:
            y = abs(float(np.asarray(positions["y"], dtype=float).ravel()[gauge_idx]))
        except (KeyError, TypeError, ValueError, IndexError):
            return None
        scale = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}.get(str(positions.get("unit", "mm")), 1e-3)
        return y * scale if np.isfinite(y) and y > 0 else None

    def _set_parameters(self, Cf, y, Xc, Gc):
        self.Cf.set(Cf)
        self.y.set(y)
        self.Xc.set(Xc)
        self.Gc.set(Gc)

    def _set_default_parameters(self):
        self.x_lim_min, self.x_lim_max = -0.1, 0.1
        try:
            speed = read_arrivals(self.strain_block(self.event), self.event)["rupture_speed"]
            self.Cf.set(float(np.abs(speed)))
        except (KeyError, TypeError, ValueError):
            self.Cf.set(10)
        self.y.set(8e-3)
        self.Xc.set(1)
        self.Gc.set(1)
        if self.stress_mode:                               # what the record itself says about the sensor and its span
            distance = self.gauge_distance(self.default_gauge())
            if distance is not None:
                self.y.set(distance)
            t = self._time()
            if t.size and t[0] > self.x_lim_min and t[-1] < self.x_lim_max:
                self.x_lim_min, self.x_lim_max = float(t[0]), float(t[-1])

    def _clear_vlines(self):
        for line in (self.vlines + self.vlines_twin + [l for lines in self.vlines_other for l in lines]
                     + self.base_lines):
            try:
                line.remove()
            except (ValueError, NotImplementedError):
                pass
        self.vlines = []
        self.vlines_twin = []
        self.vlines_other = []
        self.base_lines = []

    def set_lines(self, positions) -> None:
        """Put the three marker lines at ``positions`` (the artists when drawn)."""
        positions = [float(p) for p in positions]
        self.line_positions = list(positions)
        for lines in [self.vlines, self.vlines_twin] + list(self.vlines_other):
            for line, x in zip(lines, positions):
                line.set_xdata([x, x])

    # ------------------------------------------------ levels of a stress record
    def baseline_window(self, t, positions) -> tuple:
        """``(start, end)`` of the background window: from ``x_base`` (the
        record's start when it was never moved) to the left marker line."""
        end = min(positions)
        start = float(t[0]) if self.x_base is None else float(self.x_base)
        return (start, end) if start <= end else (end, start)

    def baseline_mask(self, t, positions) -> np.ndarray:
        """The samples of the background window; the one nearest to its end
        when the window holds none."""
        start, end = self.baseline_window(t, positions)
        mask = (t >= start) & (t <= end)
        if not mask.any():
            mask[int(np.argmin(np.abs(t - end)))] = True
        return mask

    def level_window(self, index: int) -> slice:
        """The samples a level is read over at one line: the Filter Window
        centred on ``index`` (noise on a single sample would shift the curve)."""
        half = max(self._filter_window_length() // 2, 0)
        return slice(max(index - half, 0), index + half + 1)

    def to_background(self) -> bool:
        """True when the record's zero is the level before the front and the fit
        window runs from background end (``Model zero: background`` or ``rise
        onset``), False when the model's zero is the residual level at fit end."""
        return self.stress_mode and self.reference_var.get() in ("background", "rise onset")

    def onset_mode(self) -> bool:
        """True with ``Model zero: rise onset`` (the model is 0 until :attr:`x_onset`)."""
        return self.stress_mode and self.reference_var.get() == "rise onset"

    def drop_mode(self) -> bool:
        """True with ``Model zero: first drop`` (the fit window ends where the first drop pauses)."""
        return self.stress_mode and self.reference_var.get() == "first drop"

    def fit_weights(self, t_fit, tip) -> np.ndarray:
        """The weight of each sample of the fit window: ``RISE_WEIGHT`` ahead of
        the tip with ``Model zero: first drop``, 1 otherwise."""
        t_fit = np.asarray(t_fit, dtype=float)
        if self.drop_mode():
            return np.where(t_fit < tip, RISE_WEIGHT, 1.0)
        return np.ones_like(t_fit)

    def from_onset(self, t, model: dict, onset) -> dict:
        """The model components 0 before ``onset`` and minus their value there
        after it; unchanged without an onset."""
        if onset is None:
            return model
        out = {}
        for c, values in model.items():
            at = np.interp(float(onset), t, values) if np.all(np.diff(t) > 0) else values[int(np.argmin(np.abs(t - onset)))]
            out[c] = np.where(t < onset, 0.0, values - at)
        return out

    def fit_mask(self, t, positions) -> np.ndarray:
        """The samples of the fit window of a stress record: tip .. fit end, or
        background end .. fit end when the model's zero is the background."""
        x_min, x_tip, x_max = sorted(positions)
        return (t >= (x_min if self.to_background() or self.drop_mode() else x_tip)) & (t <= x_max)

    def referenced(self, component, measured, model, base, fit, i_max, weights=None):
        """A stress component and its model on the levels they are compared on.

        The measured trace minus its background (mean over ``base``).  The
        model's sigma_xx and sigma_yy minus theirs.  The model's sigma_xy: with
        the zero at fit end, shifted to the measured trace's mean over the fit
        window ``fit`` (when that holds no sample: attached at ``i_max``,
        x_max, over :meth:`level_window`); with the zero at the background,
        minus its own background like the others, never shifted."""
        data = measured - float(np.mean(measured[base]))
        if self.drop_mode() and np.any(fit):               # every component onto the trace over the window
            w = np.ones(int(np.sum(fit))) if weights is None else np.asarray(weights, dtype=float)
            ok = np.isfinite(model[fit])
            if not ok.any():
                return data, model
            offset = float(np.sum((w * (data[fit] - model[fit]))[ok]) / np.sum(w[ok]))
            return data, model + offset
        if component == "xy" and not self.to_background():
            window = fit if np.any(fit) else self.level_window(i_max)
            return data, model - float(np.mean(model[window])) + float(np.mean(data[window]))
        return data, model - float(np.mean(model[base]))

    def line_styles(self, positions) -> list:
        """``(name, style)`` for each of the three marker lines, in the order
        they are held: a stress record names them by position, left to right
        (:data:`LINE_ROLES`); a record in volts draws them alike, unnamed."""
        if not self.stress_mode:
            return [("", MARKER_STYLE)] * len(positions)
        rank = {int(i): r for r, i in enumerate(np.argsort(positions, kind="stable"))}
        return [LINE_ROLES[rank[i]] for i in range(len(positions))]

    def current_line_positions(self):
        """x positions of the three marker lines (from the artists when present)."""
        if self.vlines:
            return [float(line.get_xdata()[0]) for line in self.vlines]
        if self.line_positions:
            return list(self.line_positions)
        # evenly spaced across the view: 5 points, keep the middle 3
        return list(np.linspace(self.x_lim_min, self.x_lim_max, 5)[1:-1])

    # --------------------------------------------------------------- filter
    def toggle_filter(self):
        self.set_filtering(not self.filtering)
        self.update_plot()

    def set_filtering(self, on: bool) -> None:
        """Filter the traces (Savitzky-Golay over the Filter Window) or not; the button says which."""
        self.filtering = bool(on)
        if self.filtering:
            self.filter_button.config(text="Filter On", relief="sunken")
        else:
            self.filter_button.config(text="Filter Off", relief="raised")

    def validate_filter_window(self, value):
        """Validate that the filter window value is an odd integer."""
        if value == "":  # Allow empty field for editing
            return True
        try:
            val = int(value)
            return 3 <= val <= 201 and val % 2 == 1
        except ValueError:
            return False

    def _filter_window_length(self):
        window_length = self.filter_window.get()
        if window_length % 2 == 0:
            window_length += 1
            self.filter_window.set(window_length)
        return window_length

    def _strain(self, gauge_idx):
        """One channel as it is fitted, Savitzky-Golay filtered when filtering is
        on: strain from a record in volts, stress in Pa from a record in stress."""
        raw = waveform_data(self.strain_block(self.event))[gauge_idx]
        if self.stress_mode:
            strain = np.asarray(raw, dtype=float) * self.stress_scale
        else:
            strain = voltage_to_strain(raw)
        if self.filtering:
            strain = signal.savgol_filter(strain, self._filter_window_length(), 2)
        return strain

    def eyy_gauge(self):
        """Index of the channel of the lower panel, or None: channel ``EYY_GAUGE``
        of a record in volts; for a stress record, the ``sigma_yy`` channel of
        the selected sensor (the selected name with ``sigma_xy`` -> ``sigma_yy``)."""
        if self.stress_mode:
            return self.sensor_channels().get("yy")
        return self.EYY_GAUGE if 0 <= self.EYY_GAUGE < self.num_gauges else None

    def _time(self):
        return waveform_time(self.strain_block(self.event)) - self.event["event_time"]

    def _model_components(self, t, x_tip, Xc, Gc) -> dict:
        """Cohesive-zone prediction along the gauge line at times ``t`` as
        ``{'xy', 'xx', 'yy'}``, in the quantity of :meth:`_strain`: strains, or
        stresses in Pa for a stress record."""
        Cf = self.Cf.get()
        x_zeroed = -t * Cf + x_tip * Cf  # position relative to the tip, in meters
        delta_sigma_xx, delta_sigma_xy, delta_sigma_yy = cohesive_delta_sigmas(
            x_zeroed, self.y.get(), Xc, Cf, self.C_s, self.C_d, self.nu, Gc, self.E)
        if self.stress_mode:
            return {"xy": delta_sigma_xy, "xx": delta_sigma_xx, "yy": delta_sigma_yy}
        delta_e_xx, delta_e_xy, delta_e_yy = stress_to_strain(
            self.E, self.nu, delta_sigma_xx, delta_sigma_xy, delta_sigma_yy)
        return {"xy": delta_e_xy, "xx": delta_e_xx, "yy": delta_e_yy}

    def _model_strains(self, t, x_tip, Xc, Gc):
        """The (xy, yy) pair of :meth:`_model_components`."""
        model = self._model_components(t, x_tip, Xc, Gc)
        return model["xy"], model["yy"]

    # ----------------------------------------------------------------- plot
    def update_plot(self, event=None):
        self.switch_sensor()
        self.keep_to_model()
        line_positions = self.current_line_positions()

        xlim_temp = self.axs[0].get_xlim()
        for ax in self.axs:
            ax.clear()

        t = self._time()
        sensor = self.sync_gauge()
        gauge = self.strain_gauge.get()
        self.channel_var.set(self.sensor_label())
        if self.stress_mode:                               # only the components the sensor has can be ticked
            available = self.sensor_channels()
            for component, box in self.fit_boxes.items():
                usable = component in available and self.channel_valid(available[component])
                box.state(["!disabled"] if usable else ["disabled"])
        scale = 1e-6 if self.stress_mode else 1.0          # a stress record is drawn in MPa; strains as they are

        if self.stress_mode:
            # every trace minus its background; see ``referenced`` for the model's levels
            x_min, x_tip, x_max = sorted(line_positions)
            base = self.baseline_mask(t, line_positions)
            fit = self.fit_mask(t, line_positions)
            i_max = int(np.argmin(np.abs(t - x_max)))
            self.hint_var.set(DROP_HINT if self.drop_mode() else ONSET_HINT if self.onset_mode() else
                              BACKGROUND_HINT if self.to_background() else STRESS_HINT)
            weights = self.fit_weights(t[fit], x_tip)
        else:
            # Exy is zeroed at x_max (the level behind the front), Eyy at x_min (before it arrives)
            x_tip = line_positions[1]
            idx_zero = {"xy": int(np.argmin(np.abs(t - line_positions[2])))}
            idx_zero["xx"] = idx_zero["yy"] = int(np.argmin(np.abs(t - line_positions[0])))
        with np.errstate(all="ignore"):
            model = self._model_components(t, x_tip, self.Xc.get(), self.Gc.get())
            if self.onset_mode():
                if self.x_onset is None or not x_min <= self.x_onset < x_tip:
                    self.x_onset = float(x_min)               # no onset yet (or outside the window): the window start
                model = self.from_onset(t, model, self.x_onset)
        for ax, (component, channel) in zip(self.axs, self.panels()):
            label = f"sigma_{component}" if self.stress_mode else f"E{component}"
            if channel is not None:
                measured = self._strain(channel)
                if self.stress_mode:
                    data, curve = self.referenced(component, measured, model[component], base, fit, i_max, weights)
                else:
                    zero = idx_zero[component]
                    data, curve = measured - measured[zero], model[component] - model[component][zero]
                if self.stress_mode and not self.channel_valid(channel):
                    # flagged by the record: shown for its timing, never compared with the model
                    ax.plot(t, data * scale, color='0.6', label=f"{label} (not valid)", linewidth=0.8, zorder=2)
                    ax.text(0.5, 0.9, f"{label} is flagged not valid in this record: left out of the fit",
                            ha='center', va='center', transform=ax.transAxes, color='gray')
                    ax.set_ylabel(f"{label} (MPa)")
                    continue
                ax.plot(t, data * scale, COMPONENT_STYLE[component], label=label, linewidth=0.8, zorder=2)
                if self.stress_mode and fit.any():         # the model counts inside the fit window: faint outside it
                    ax.plot(t, curve * scale, **MODEL_OUTSIDE_STYLE)
                    ax.plot(t[fit], curve[fit] * scale, label='CZM', **MODEL_STYLE)
                    if self.to_background() or self.drop_mode():   # show what is fitted: the drop below the background
                        inside = np.concatenate([data[fit], curve[fit][np.isfinite(curve[fit])]]) * scale   # is not
                        low, high = float(inside.min()), float(inside.max())
                        span = max(high - low, 1e-9)
                        ax.set_ylim(low - span, high + 0.5 * span)
                else:
                    ax.plot(t, curve * scale, label='CZM', **MODEL_STYLE)
            elif self.stress_mode:
                ax.text(0.5, 0.5, f"no {label} channel for {sensor or self.channel_name(gauge) or f'channel {gauge}'}",
                        ha='center', va='center', transform=ax.transAxes, color='gray')
            else:
                ax.text(0.5, 0.5, f"no Eyy gauge: channel {self.EYY_GAUGE} missing "
                                  f"({self.num_gauges} strain channels)",
                        ha='center', va='center', transform=ax.transAxes, color='gray')
            ax.set_ylabel(f"{label} (MPa)" if self.stress_mode else label)
        self.base_lines = []
        if self.stress_mode:
            start, end = self.baseline_window(t, line_positions)
            for ax in self.axs:                            # the background window (grey) with its movable start,
                ax.axvspan(start, end, color='0.85', alpha=0.6, zorder=0)        # and the fit window (red)
                ax.axvspan(x_min if self.to_background() or self.drop_mode() else x_tip, x_max, color='crimson',
                           alpha=0.08, zorder=0)
                self.base_lines.append(ax.axvline(x=start, color='0.35', linestyle=':'))
                if self.onset_mode() and self.x_onset is not None:
                    ax.axvline(x=self.x_onset, color='crimson', linestyle=':', linewidth=1.0, alpha=0.8, zorder=1)
            top = self.axs[0]                              # the lines' names, along the top of the top panel
            named = [(start, "background start", "left", "0.35")]
            named += [(x, name, "left" if name == "fit end" else "right", style["color"])
                      for x, (name, style) in zip(line_positions, self.line_styles(line_positions))]
            for x, name, side, color in named:
                top.text(x, 0.98, f" {name} ", transform=top.get_xaxis_transform(), ha=side, va='top',
                         fontsize=9, color=color, clip_on=True, zorder=6,
                         bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 0.5})
            if not np.isfinite(model["xy"]).any():
                self.axs[0].text(0.5, 0.9, f"no model: no steady solution at Cf = {self.Cf.get():g} m/s (between C_R = "
                                           f"{rayleigh_speed(self.C_s, self.C_d):.0f} and C_s = {self.C_s:.0f} m/s, "
                                           f"or above C_d = {self.C_d:.0f} m/s)",
                                 ha='center', va='center', transform=self.axs[0].transAxes, color='crimson')
        self.axs[-1].set_xlabel('Time (s)')
        self.figure.suptitle(self.figure_title())

        self.vlines = []
        self.vlines_twin = []
        self.vlines_other = [[] for _ in self.axs[2:]]
        for x_pos, (_, style) in zip(line_positions, self.line_styles(line_positions)):
            self.vlines.append(self.axs[0].axvline(x=x_pos, **style))
            self.vlines_twin.append(self.axs[1].axvline(x=x_pos, **style))
            for ax, lines in zip(self.axs[2:], self.vlines_other):
                lines.append(ax.axvline(x=x_pos, **style))
        self.line_positions = list(line_positions)
        if self.stress_mode:
            self.result_var.set(self.result_text())

        for ax in self.axs:
            ax.grid(True)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        self.axs[0].set_xlim(xlim_temp)
        self.canvas.draw()

    # ------------------------------------------------------------- dragging
    def on_mouse_press(self, event):
        if self.toolbar_active() or event.button != 1 or not event.inaxes or event.xdata is None:
            return
        xlim = self.axs[0].get_xlim()
        tolerance = 0.01 * (xlim[1] - xlim[0])
        for i, vline in enumerate(self.vlines):
            if abs(event.xdata - vline.get_xdata()[0]) < tolerance:
                self.drag_active = True
                self.active_line_idx = i
                break
        else:
            if self.base_lines and abs(event.xdata - self.base_lines[0].get_xdata()[0]) < tolerance:
                self.drag_base = True                      # the start of the background window

    def on_mouse_release(self, event):
        self.drag_active = False
        self.drag_base = False
        self.active_line_idx = None

    def on_mouse_move(self, event):
        if self.toolbar_active():
            return
        if self.drag_active and event.inaxes and self.active_line_idx is not None:
            self.move_line(self.active_line_idx, event.xdata)
        elif self.drag_base and event.inaxes and event.xdata is not None:
            self.move_baseline(event.xdata)

    def move_baseline(self, new_x) -> None:
        """Move the start of the background window to ``new_x`` and redraw."""
        self.x_base = float(new_x)
        self.update_plot()

    def move_line(self, idx, new_x):
        """Move marker pair ``idx`` to ``new_x`` and redraw."""
        new_x = float(new_x)
        self.vlines[idx].set_xdata([new_x, new_x])
        self.vlines_twin[idx].set_xdata([new_x, new_x])
        for lines in self.vlines_other:
            lines[idx].set_xdata([new_x, new_x])
        self.update_plot()

    # ------------------------------------------------------------------ fit
    def build_fit_objective(self):
        """Return ``objective([Gc, Xc])`` for the data between the tip and max lines.

        A record in volts: the sum of squared residuals (in nano-strain)
        between the zeroed measured Exy and the cohesive-zone prediction over
        the tip..max window.  A stress record: the same sum (in kPa) over every
        component of :meth:`fit_components` at once, sigma_xy zeroed at x_max
        and sigma_xx, sigma_yy at x_min, as they are drawn.  Returns None when
        the three marker lines are not available, no samples lie inside the
        window, or no component is ticked.
        """
        if len(self.vlines) < 3:
            print("Need 3 vertical lines to define fitting region")
            return None
        t0, t1, t2 = sorted(self.current_line_positions())

        self.sync_gauge()
        t = self._time()
        exy = self._strain(self.strain_gauge.get())
        mask = self.fit_mask(t, [t0, t1, t2]) if self.stress_mode else (t >= t1) & (t <= t2)
        if not np.any(mask):
            print("No samples between the tip and max lines")
            return None
        t_fit = t[mask]
        if self.stress_mode:
            return self.build_joint_objective(t, t_fit, mask, t0, t1, t2)
        exy_fit = exy[mask]
        idx_zero = int(np.argmin(np.abs(t_fit - t2)))
        exy_fit = exy_fit - exy_fit[idx_zero]

        residual_scale = 1e9   # strain -> nano-strain

        def objective(params):
            Gc, Xc = params
            delta_e_xy, _ = self._model_strains(t_fit, t1, Xc, Gc)
            delta_e_xy = delta_e_xy - delta_e_xy[idx_zero]
            return float(np.sum(((exy_fit - delta_e_xy) * residual_scale) ** 2))

        return objective

    def build_joint_objective(self, t, t_fit, mask, t0, t1, t2):
        """The objective of a stress record: every ticked component of the
        selected sensor over the window, on the levels they are drawn on
        (:meth:`referenced`), residuals in kPa.  ``n_values`` on the returned
        function is the number of values it sums."""
        components = self.fit_components()
        if not components:
            print("No component ticked to fit")
            return None
        channels = self.sensor_channels()
        base = self.baseline_mask(t, [t0, t1, t2])
        i_max = int(np.argmin(np.abs(t - t2)))
        targets = {}
        for component in components:
            measured = self._strain(channels[component])
            targets[component] = (measured - float(np.mean(measured[base])))[mask]
        t_base = t[base]
        t_model = np.concatenate([t_fit, t_base])                   # the fit window, then the background window
        n = t_fit.size

        shifted = not self.to_background()

        onset_mode = self.onset_mode()

        if self.drop_mode():
            def objective(params):
                """Each component shifted by its weighted mean misfit; a third value moves the tip."""
                Gc, Xc = params[:2]
                tip = params[2] if len(params) > 2 else t1
                w = self.fit_weights(t_fit, tip)
                with np.errstate(all="ignore"):
                    model = self._model_components(t_fit, tip, Xc, Gc)
                total = 0.0
                for component in components:
                    r = (targets[component] - model[component]) * 1e-3              # Pa -> kPa
                    r = r - np.sum(w * r) / np.sum(w)
                    total += float(np.sum(w * r ** 2))
                return total

            objective.n_values = n * len(components)
            return objective

        def objective(params):
            Gc, Xc = params[:2]
            if onset_mode:                                 # a third value is the rise onset; the tip stays at its line
                tip = t1
                onset = params[2] if len(params) > 2 else (self.x_onset if self.x_onset is not None else t0)
            else:
                tip = params[2] if len(params) > 2 else t1     # a third value moves the tip (Auto, background zero)
            with np.errstate(all="ignore"):
                model = self._model_components(t_model, tip, Xc, Gc)
                if onset_mode:
                    model = {c: np.where(t_model < onset, 0.0, v - np.interp(onset, t_fit, v[:n]))
                             for c, v in model.items()}
            total = 0.0
            for component in components:
                values = model[component]
                if component == "xy" and shifted:   # shifted to the measured mean over the fit window
                    curve = values[:n] - float(np.mean(values[:n])) + float(np.mean(targets[component]))
                else:                       # referred to the background window, as the data
                    curve = values[:n] - float(np.mean(values[n:]))
                total += float(np.sum(((targets[component] - curve) * 1e-3) ** 2))    # Pa -> kPa
            return total

        objective.n_values = n * len(components)
        return objective

    def result_text(self) -> str:
        """The misfit of the current parameters over the fit window of a stress
        record, with the peak strength they imply and Auto's note on ``Cf``."""
        if len(self.vlines) < 3:
            return self.auto_note
        t0, t1, t2 = sorted(self.current_line_positions())
        t = self._time()
        mask = self.fit_mask(t, [t0, t1, t2])
        components = self.fit_components()
        if not mask.any() or not components:
            if components:
                return "no sample in the fit window"
            channels = self.sensor_channels()
            flagged = [c for c in COMPONENTS if c in channels and not self.channel_valid(channels[c])]
            return ("no valid component to fit: " + ", ".join(flagged) + " flagged not valid in this record"
                    if flagged and len(flagged) == len(channels) else "no component ticked to fit")
        try:
            objective = self.build_joint_objective(t, t[mask], mask, t0, t1, t2)
            value = objective([self.Gc.get(), self.Xc.get()])
        except (tk.TclError, ValueError, FloatingPointError):
            return self.auto_note
        if not np.isfinite(value):
            return "no model at these parameters"
        rms = np.sqrt(value / objective.n_values) * 1e-3                           # kPa -> MPa
        window = (t2 - t0) if self.to_background() or self.drop_mode() else (t2 - t1)
        text = (f"fit window {1e6 * window:.0f} us, {', '.join(components)}:  misfit (rms) {rms:.3f} MPa"
                f"   |   tau_p = {self.fit_context().get('tau_p', float('nan')) / 1e6:.2f} MPa")
        if "xy" in components:
            xy = self._strain(self.sensor_channels()["xy"])
            if self.drop_mode():                            # the first drop: peak to pause, on the smoothed trace
                smooth = signal.savgol_filter(xy, min(51, xy.size - 1 - (xy.size % 2 == 0)), 2) if xy.size > 53 else xy
                first, last = (int(np.argmin(np.abs(t - x))) for x in (t1, t2))
                text += f"   |   first drop = {(smooth[first] - smooth[last]) / 1e6:.3f} MPa"
            elif self.to_background():                      # how far sigma_xy rises above its background in the window
                smooth = signal.savgol_filter(xy, min(31, xy.size - 1 - (xy.size % 2 == 0)), 2) if xy.size > 33 else xy
                above = float(np.max(smooth[mask]) - np.mean(xy[self.baseline_mask(t, [t0, t1, t2])]))
                text += f"   |   peak above the background = {above / 1e6:.3f} MPa"
            else:                                           # the measured drop of sigma_xy over the fit window
                first, last = (int(np.argmin(np.abs(t - x))) for x in (t1, t2))
                drop = float(np.mean(xy[self.level_window(first)]) - np.mean(xy[self.level_window(last)]))
                text += f"   |   drop over the window = {drop / 1e6:.2f} MPa"
        regime = rupture_regime(self.Cf.get(), self.C_s, self.C_d)
        text += (f"   |   Cf = {abs(self.Cf.get()) / self.C_s:.2f} C_s, supershear model" if regime == "supershear" else
                 f"   |   Cf = {abs(self.Cf.get()) / rayleigh_speed(self.C_s, self.C_d):.2f} C_R, sub-Rayleigh model")
        without = objective([1e-12, self.Xc.get()])                                # the same with no model at all
        if np.isfinite(without) and value >= 0.9 * without:
            text += "   |   no better than no model: these components do not follow it"
        elif any(not 1.01 * low < v < 0.99 * high for v, (low, high) in zip((self.Gc.get(), self.Xc.get()), STRESS_BOUNDS)):
            text += "   |   Gc or Xc is at the limit of the search: these data do not constrain it"
        return f"{text}   |   {self.auto_note}" if self.auto_note else text


    def fit_parameters(self, tip_range: float = 0.0):
        """Fit Gc and Xc to the data between the tip and max lines (see
        :meth:`build_fit_objective`).  For a stress record a positive
        ``tip_range`` (s) also moves the tip, by at most that much, and puts
        the tip line where the fit ends up.

        Returns the scipy ``OptimizeResult`` (with ``initial_fun`` added: the
        objective at the starting guess), or None if no fit could be set up.
        """
        objective = self.build_fit_objective()
        if objective is None:
            return None
        if self.onset_mode():
            return self.fit_with_onset(objective)
        if self.drop_mode():
            return self.fit_with_drop(objective)
        if self.stress_mode and tip_range > 0:
            return self.fit_with_tip(objective, float(tip_range))

        initial_guess = [self.Gc.get(), self.Xc.get()]
        bounds = ((1e-6, None), (1e-6, None))
        if self.stress_mode:
            # Gc and Xc span orders of magnitude between samples: search their logarithms
            initial_guess = [max(v, 1e-6) for v in initial_guess]
            if not np.isfinite(objective(initial_guess)):
                print("No fit: the model has no value at these parameters (Cf must be below the Rayleigh speed)")
                return None
            start = objective(initial_guess)
            result = optimize.minimize(lambda u: objective(np.exp(u)), np.log(initial_guess), method='Nelder-Mead',
                                       bounds=[tuple(np.log(b)) for b in STRESS_BOUNDS],
                                       options={"xatol": 1e-4, "fatol": max(1e-7 * start, 1e-9), "maxiter": 2000})
            result.x = np.exp(result.x)
            if not result.success and np.isfinite(result.fun) and result.fun <= start:
                result.success = True                      # out of iterations, yet no worse than the start: keep it
        else:
            result = optimize.minimize(objective, initial_guess, bounds=bounds, method='L-BFGS-B')
        result.initial_fun = objective(initial_guess)

        if result.success:
            self.Gc.set(float(result.x[0]))
            self.Xc.set(float(result.x[1]))
            self.update_plot()
            print(f"Fitted parameters: Gc={result.x[0]:.2e}, Xc={result.x[1]:.2f}")
        else:
            print("Fitting failed:", result.message)
        return result

    def fit_with_onset(self, objective):
        """The fit with ``Model zero: rise onset``: log Gc, log Xc and the onset
        (between background end and the tip) from several starting points, the
        tip held at its line."""
        t0, t1, _ = sorted(self.current_line_positions())
        start_onset = self.x_onset if self.x_onset is not None and t0 <= self.x_onset < t1 else t0
        start = objective([max(self.Gc.get(), 1e-6), max(self.Xc.get(), 1e-6), start_onset])
        if not np.isfinite(start):
            print("No fit: the model has no value at these parameters")
            return None
        bounds = [tuple(np.log(b)) for b in STRESS_BOUNDS]

        def cost(u):
            if not (bounds[0][0] <= u[0] <= bounds[0][1] and bounds[1][0] <= u[1] <= bounds[1][1] and t0 <= u[2] < t1):
                return np.inf
            value = objective([np.exp(u[0]), np.exp(u[1]), u[2]])
            return value if np.isfinite(value) else np.inf

        span = t1 - t0
        guesses = [(np.log(max(self.Gc.get(), 1e-6)), np.log(max(self.Xc.get(), 1e-6)), start_onset)]
        guesses += [(np.log(max(self.Gc.get(), 1e-6)) + dg, np.log(max(self.Xc.get(), 1e-6)) + dx, t0 + f * span)
                    for dg in (-1.5, 0.0, 1.5) for dx in (-1.0, 0.5) for f in (0.05, 0.5)]
        best = min((optimize.minimize(cost, g, method='Nelder-Mead',
                                      options={"xatol": 1e-7, "fatol": max(1e-9 * start, 1e-12), "maxiter": 3000})
                    for g in guesses), key=lambda r: r.fun)
        result = optimize.OptimizeResult(x=np.array([np.exp(best.x[0]), np.exp(best.x[1]), best.x[2]]), fun=float(best.fun),
                                         success=bool(np.isfinite(best.fun) and best.fun <= start),
                                         message="Gc, Xc and the rise onset fitted", initial_fun=start)
        if result.success:
            self.Gc.set(float(result.x[0])), self.Xc.set(float(result.x[1]))
            self.x_onset = float(result.x[2])
            self.update_plot()
            print(f"Fitted parameters: Gc={result.x[0]:.2e}, Xc={result.x[1]:.3g}, rise onset at {result.x[2]:.6f} s")
        return result

    def fit_with_drop(self, objective):
        """The fit with ``Model zero: first drop``: log Gc, log Xc and the tip
        (within ``DROP_TIP_RANGE`` of its line) from several starting points."""
        positions = self.current_line_positions()
        order = np.argsort(positions, kind="stable")
        tip_index, tip0 = int(order[1]), float(sorted(positions)[1])
        g0, x0 = np.log(max(self.Gc.get(), 1e-6)), np.log(max(self.Xc.get(), 1e-6))
        start = objective([np.exp(g0), np.exp(x0), tip0])
        if not np.isfinite(start):
            print("No fit: the model has no value at these parameters")
            return None
        bounds = [tuple(np.log(b)) for b in STRESS_BOUNDS]

        def cost(u):
            if not (bounds[0][0] <= u[0] <= bounds[0][1] and bounds[1][0] <= u[1] <= bounds[1][1]
                    and abs(u[2] - tip0) <= DROP_TIP_RANGE):
                return np.inf
            value = objective([np.exp(u[0]), np.exp(u[1]), u[2]])
            return value if np.isfinite(value) else np.inf

        guesses = [(g0 + dg, x0 + dx, tip0 + f * DROP_TIP_RANGE)
                   for dg in (-2.0, 0.0, 2.0) for dx in (-1.0, 0.0, 1.0) for f in (-0.5, 0.0, 0.5)]
        best = min((optimize.minimize(cost, g, method='Nelder-Mead',
                                      options={"xatol": 1e-8, "fatol": max(1e-10 * start, 1e-12), "maxiter": 2000})
                    for g in guesses), key=lambda r: r.fun)
        result = optimize.OptimizeResult(x=np.array([np.exp(best.x[0]), np.exp(best.x[1]), best.x[2]]), fun=float(best.fun),
                                         success=bool(np.isfinite(best.fun) and best.fun <= start),
                                         message="Gc, Xc and the tip fitted", initial_fun=start)
        if result.success:
            self.Gc.set(float(result.x[0])), self.Xc.set(float(result.x[1]))
            positions[tip_index] = float(result.x[2])
            self.set_lines(positions)
            self.update_plot()
            print(f"Fitted parameters: Gc={result.x[0]:.2e}, Xc={result.x[1]:.3g}, tip at {result.x[2]:.6f} s")
        return result

    def fit_with_tip(self, objective, tip_range: float):
        """The fit of a stress record with the tip time free within
        ``tip_range`` of where its line stands.  For each trial tip, log Gc and
        log Xc are fitted; the tip is searched on a coarse grid, then refined
        around the best one."""
        positions = self.current_line_positions()
        order = np.argsort(positions, kind="stable")
        tip_index, tip0 = int(order[1]), float(sorted(positions)[1])
        best = {"values": [max(self.Gc.get(), 1e-6), max(self.Xc.get(), 1e-6)]}
        start = objective(best["values"] + [tip0])
        if not np.isfinite(start):
            print("No fit: the model has no value at these parameters")
            return None
        bounds = [tuple(np.log(b)) for b in STRESS_BOUNDS]

        def at_tip(tip):
            """The misfit with Gc and Xc fitted at one tip time (starting from the best pair so far)."""
            guess = np.log(best["values"])
            inner = optimize.minimize(lambda u: objective([np.exp(u[0]), np.exp(u[1]), tip]), guess, method='Nelder-Mead',
                                      bounds=bounds, options={"xatol": 1e-3, "fatol": max(1e-7 * start, 1e-9),
                                                              "maxiter": 400})
            if np.isfinite(inner.fun) and inner.fun < best.get("fun", np.inf):
                best.update(fun=float(inner.fun), values=[float(np.exp(inner.x[0])), float(np.exp(inner.x[1]))], tip=tip)
            return float(inner.fun) if np.isfinite(inner.fun) else np.inf

        grid = tip0 + tip_range * np.linspace(-1, 1, 9)
        coarse = [at_tip(float(tip)) for tip in grid]
        k = int(np.argmin(coarse))
        low, high = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
        optimize.minimize_scalar(at_tip, bounds=(float(low), float(high)), method='bounded',
                                 options={"xatol": 1e-3 * tip_range, "maxiter": 30})
        result = optimize.OptimizeResult(x=np.array(best["values"] + [best.get("tip", tip0)]),
                                         fun=best.get("fun", start), success="fun" in best and best["fun"] <= start,
                                         message="tip, Gc and Xc fitted", initial_fun=start)
        if result.success:
            self.Gc.set(float(result.x[0]))
            self.Xc.set(float(result.x[1]))
            positions[tip_index] = float(result.x[2])
            self.set_lines(positions)
            self.update_plot()
            print(f"Fitted parameters: Gc={result.x[0]:.2e}, Xc={result.x[1]:.3g}, tip at {result.x[2]:.6f} s")
        else:
            print("Fitting failed: no tip time did better than the start")
        return result

    # ----------------------------------------------------------------- auto
    def smoothed_changes(self, channel):
        """``(t, fs, lag, smooth, step)`` of one channel of a stress record: the
        trace (Pa) smoothed over 50 us and its change over 50 us (``lag``
        samples); None for a record too short to look at."""
        t = self._time()
        if t.size < 50:
            return None
        fs = 1.0 / float(np.median(np.diff(t)))
        lag = int(np.clip(round(50e-6 * fs), 3, t.size // 4))
        window = min(lag | 1, t.size - 1 - (t.size % 2 == 0))
        raw = np.asarray(waveform_data(self.strain_block(self.event))[channel], dtype=float) * self.stress_scale
        smooth = signal.savgol_filter(raw, max(window, 5), 2)
        return t, fs, lag, smooth, smooth[lag:] - smooth[:-lag]

    def arrival(self, channel) -> float | None:
        """When the front reaches a sensor: the moment its smoothed trace first
        leaves the level it had before its largest 50 us change (by 5 times
        that level's scatter, at least a tenth of the change), looked for in
        the 0.5 ms before the change.  Rise or drop, so a channel flagged not
        valid still tells the time.  None without a clear change (below
        ``CLEAR_FRONT`` times the scatter of the 50 us changes)."""
        looked = self.smoothed_changes(channel)
        if looked is None:
            return None
        t, fs, lag, smooth, step = looked
        i = int(np.argmax(np.abs(step)))
        noise = 1.4826 * float(np.median(np.abs(step - np.median(step))))
        if abs(step[i]) < CLEAR_FRONT * noise:
            return None
        half_ms = max(int(round(500e-6 * fs)), 1)
        lo = max(i - half_ms, 0)
        quiet = smooth[max(lo - half_ms, 0): lo] if lo > 1 else smooth[: lo + 1]
        level, scatter = float(np.median(quiet)), float(np.std(quiet))
        away = np.abs(smooth[lo: i + lag + 1] - level) > max(5 * scatter, 0.1 * abs(step[i]))
        return float(t[lo + int(np.argmax(away))]) if away.any() else float(t[min(i + lag // 2, t.size - 1)])

    def front(self, channel) -> dict | None:
        """The rupture front on one channel of a stress record, from the trace
        smoothed over 50 us: ``change`` (the largest drop over 50 us, negative, Pa),
        ``t_front`` (when), ``t_peak`` (the maximum before it, within 0.3 ms),
        ``t_end`` (the end of the initial rapid drop: where the 50 us change
        has fallen to a quarter of the steepest), ``size`` (the level at the
        peak minus the level there, Pa) and ``noise`` (the robust scatter of the
        50 us changes over the whole record, Pa: pure noise reaches about 4.5
        times it somewhere).  None for a record too short to look at."""
        looked = self.smoothed_changes(channel)
        if looked is None:
            return None
        t, fs, lag, smooth, step = looked
        i = int(np.argmin(step))                            # the largest drop: sigma_xy falls behind the front
        sign = -1.0
        before = max(i - int(round(300e-6 * fs)), 0)
        i_peak = before + int(np.argmin(sign * smooth[before: i + lag // 2 + 1]))
        # the initial, rapid drop ends where the 50 us change has fallen to a quarter of its steepest value:
        # what follows (slower, and nearly simultaneous along the fault) is not the front's own weakening
        slow = np.flatnonzero(step[i:] > 0.25 * step[i])
        i_end = min(i + (int(slow[0]) if slow.size else int(round(500e-6 * fs))) + lag // 2, t.size - 1)
        i_end = max(i_end, i_peak + 1)
        size = float(smooth[i_peak] - smooth[i_end])
        noise = 1.4826 * float(np.median(np.abs(step - np.median(step))))  # robust scatter of the 50 us changes
        return {"change": float(step[i]), "t_front": float(t[min(i + lag // 2, t.size - 1)]),
                "t_peak": float(t[i_peak]), "t_end": float(t[i_end]), "size": size, "noise": noise}

    def front_delay(self, first, second, guess: float = 0.0) -> float | None:
        """The time (s) by which channel ``second`` trails channel ``first``, from
        the cross-correlation of the rates of change of their smoothed traces
        over 0.6 ms around the front on ``first``: the lag within 0.2 ms of
        ``guess`` that matches best, refined between samples.  None when
        either trace is too short there."""
        a, b = self.smoothed_changes(first), self.smoothed_changes(second)
        if a is None or b is None:
            return None
        t, fs, lag, smooth_a, step = a
        centre = int(np.argmax(np.abs(step))) + lag // 2
        half, reach, shift = int(round(300e-6 * fs)), int(round(200e-6 * fs)), int(round(guess * fs))
        start = centre - half + shift - reach                # where the lagged windows on ``second`` begin
        if centre - half < 0 or centre + half > t.size or start < 0 or start + 2 * (half + reach) > t.size or half < 4:
            return None
        rate_a = np.gradient(smooth_a)[centre - half: centre + half]
        rate_b = np.gradient(b[3])[start: start + 2 * (half + reach)]
        rate_a = rate_a - rate_a.mean()
        match = np.array([np.dot(rate_a, rate_b[k: k + 2 * half] - rate_b[k: k + 2 * half].mean())
                          for k in range(2 * reach + 1)])
        k = float(np.argmax(np.abs(match)))
        if 0 < k < 2 * reach:                               # parabola through the peak and its neighbours
            below, peak, above = (abs(match[int(k) + j]) for j in (-1, 0, 1))
            if below - 2 * peak + above:
                k += 0.5 * (below - above) / (below - 2 * peak + above)
        return (k - reach + shift) / fs

    def local_rupture_speed(self) -> tuple | None:
        """``(speed m/s, its source)``: the rupture speed where the selected
        sensor sits, from the arrival times Pick Arrivals saved for the
        sensors' sigma_xy channels: the two neighbours' distance over the
        difference of their arrivals (a sensor at either end of the line: it
        and its one neighbour).  None without saved arrivals at the sensor and
        a neighbour, or with the two arriving together."""
        if not self.stress_mode:
            return None
        arrivals = read_arrivals(self.strain_block(self.event), self.event)
        if "arrival_time" not in arrivals or "locations" not in arrivals:
            return None
        times = np.asarray(arrivals["arrival_time"], dtype=float).ravel()
        places = np.asarray(arrivals["locations"], dtype=float).ravel()
        enabled = np.asarray(arrivals.get("enabled_channels", np.ones(times.size)), dtype=bool).ravel()
        points = {name: (places[ch], times[ch]) for name, ch in self.sensors().items()
                  if ch < min(times.size, places.size, enabled.size) and enabled[ch]
                  and np.isfinite(times[ch]) and np.isfinite(places[ch]) and self.channel_valid(ch)}
        sensor = self.selected_sensor()
        if sensor not in points:
            return None
        order = sorted(points, key=lambda name: points[name][0])
        i = order.index(sensor)
        first, last = order[max(i - 1, 0)], order[min(i + 1, len(order) - 1)]
        (xa, ta), (xb, tb) = points[first], points[last]
        if first == last or xa == xb or tb == ta:
            return None
        return abs((xb - xa) * 1e-3 / (tb - ta)), f"the arrivals at {first} and {last}"   # locations in mm

    def estimate_rupture_speed(self) -> float | None:
        """Rupture speed (m/s, positive) for ``Auto``: the local one at the
        selected sensor (:meth:`local_rupture_speed`); else the one Pick
        Arrivals saved with the record; else the median, over pairs of sensors of the
        same kind (``shear_1`` and ``shear_3``, not a shear gauge and a
        rosette, whose traces differ) whose sigma_xy is valid and shows a clear
        front, of their distance over their :meth:`front_delay` (looked for
        around the difference of their :meth:`arrival` times); else the
        median slope between the :meth:`arrival` times of all the sensors and
        their positions.  None when fewer than two sensor positions are left."""
        local = self.local_rupture_speed()
        if local is not None:
            self.cf_source = local[1]
            return float(local[0])
        block = self.strain_block(self.event)
        try:
            speed = float(abs(read_arrivals(block, self.event)["rupture_speed"]))
            self.cf_source = "Pick Arrivals' line"
            return speed
        except (KeyError, TypeError, ValueError):
            pass
        self.cf_source = "the fronts"
        positions = block.get("positions") if isinstance(block, dict) else None
        sensors = self.sensors()
        if not isinstance(positions, dict) or len(sensors) < 2:
            return None
        scale = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}.get(str(positions.get("unit", "mm")), 1e-3)
        placed = {}
        for name, channel in sensors.items():
            try:
                x = float(np.asarray(positions["x"], dtype=float).ravel()[channel]) * scale
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if np.isfinite(x):
                placed[name] = (x, channel)
        clear = {name: self.arrival(channel) for name, (x, channel) in placed.items()}   # None: no clear front
        usable = [name for name in placed if clear[name] is not None and self.channel_valid(placed[name][1])]
        speeds = []
        for k, first in enumerate(usable):
            for second in usable[k + 1:]:
                if first.rstrip("0123456789") != second.rstrip("0123456789") or placed[first][0] == placed[second][0]:
                    continue
                delay = self.front_delay(placed[first][1], placed[second][1], clear[second] - clear[first])
                if delay:
                    speeds.append(abs((placed[second][0] - placed[first][0]) / delay))
        if speeds:
            return float(np.median(speeds))
        points = [(placed[name][0], clear[name]) for name in placed if clear[name] is not None]
        slopes = [(tb - ta) / (xb - xa) for k, (xa, ta) in enumerate(points) for xb, tb in points[k + 1:] if xb != xa]
        slope = float(np.median(slopes)) if slopes else 0.0
        return 1.0 / abs(slope) if slope else None

    def rise_above_background(self, channel) -> dict | None:
        """The stress above its level before the front on one channel of a
        stress record, from the trace smoothed over 15 us: ``t_peak`` (its
        maximum in the 0.3 ms before the largest drop), ``height`` above
        ``level`` (the median of the 1 ms that ends 0.3 ms before the peak;
        ``scatter`` is the standard deviation there), ``t_rise`` (when it last
        left that level before the peak) and ``t_back`` (when it first returns
        to it afterwards; None when it does not within 0.5 ms).  Leaving and
        returning are taken at 5 % of the height.  ``t_shoulder``: the last time
        from the peak on that the trace is still within ``SHOULDER`` of its
        height, where its fall begins.  None for a record too short."""
        looked = self.smoothed_changes(channel)
        if looked is None:
            return None
        t, fs, lag, _, step = looked
        raw = np.asarray(waveform_data(self.strain_block(self.event))[channel], dtype=float) * self.stress_scale
        window = max(int(round(15e-6 * fs)) | 1, 5)
        smooth = signal.savgol_filter(raw, min(window, t.size - 1 - (t.size % 2 == 0)), 2)
        i = int(np.argmin(step)) + lag // 2                   # the middle of the largest drop
        near, far = int(round(300e-6 * fs)), int(round(1e-3 * fs))
        i_peak = max(i - near, 0) + int(np.argmax(smooth[max(i - near, 0): i + 1]))
        quiet = smooth[max(i_peak - near - far, 0): max(i_peak - near, 2)]
        level, scatter = float(np.median(quiet)), float(np.std(quiet))
        height = float(smooth[i_peak] - level)
        at_level = smooth <= level + 0.05 * height
        before = np.flatnonzero(at_level[:i_peak])
        after = np.flatnonzero(at_level[i_peak: i_peak + int(round(500e-6 * fs))])
        end = i_peak + (after[0] if after.size else int(round(500e-6 * fs)))
        shoulder = np.flatnonzero(smooth[i_peak:end + 1] >= level + SHOULDER * height)
        return {"t_peak": float(t[i_peak]), "height": height, "level": level, "scatter": scatter,
                "t_rise": float(t[before[-1]]) if before.size else float(t[max(i_peak - near, 0)]),
                "t_back": float(t[i_peak + after[0]]) if after.size else None,
                "t_shoulder": float(t[min(i_peak + int(shoulder[-1]), t.size - 1)]) if shoulder.size else float(t[i_peak])}

    def first_drop(self, channel) -> dict | None:
        """The first drop after the peak of one channel of a stress record,
        on the trace smoothed twice over ``DROP_SMOOTHING``: ``t_peak`` (the maximum
        within 15 us of :meth:`rise_above_background`'s), ``t_steep`` (the
        steepest fall in the 60 us after it), ``t_pause`` (after that, the
        first local maximum of the slope that comes back ``PAUSE_RECOVERY`` of
        the way to zero within ``PAUSE_SEARCH``; None when there is none) and
        ``drop`` (peak minus the level at the pause, Pa), with the rise's
        ``height`` and ``scatter``.  None for a record too short."""
        rise = self.rise_above_background(channel)
        if rise is None:
            return None
        t = self._time()
        dt = float(np.median(np.diff(t)))
        raw = np.asarray(waveform_data(self.strain_block(self.event))[channel], dtype=float) * self.stress_scale
        n = max(int(round(DROP_SMOOTHING / dt)) | 1, 5)
        if raw.size <= n + 2:
            return None
        once = signal.savgol_filter(raw, n, 2)                # twice: once leaves wiggles in the slope that
        smooth = signal.savgol_filter(once, n, 2)              # pass for pauses a few us after the steepest fall
        slope = signal.savgol_filter(once, n, 2, deriv=1) / dt
        i0 = int(np.argmin(np.abs(t - rise["t_peak"])))
        k = int(round(15e-6 / dt))
        lo = max(i0 - k, 0)
        i_peak = lo + int(np.argmax(smooth[lo: i0 + k + 1]))
        i_steep = i_peak + int(np.argmin(slope[i_peak: i_peak + int(round(60e-6 / dt)) + 1]))
        end = min(i_steep + int(round(PAUSE_SEARCH / dt)), slope.size - 1)
        i_pause = None
        for j in signal.find_peaks(slope[i_steep: end + 1])[0]:
            if slope[i_steep + j] - slope[i_steep] >= PAUSE_RECOVERY * abs(slope[i_steep]):
                i_pause = i_steep + int(j)
                break
        return {"t_peak": float(t[i_peak]), "t_steep": float(t[i_steep]),
                "t_pause": float(t[i_pause]) if i_pause is not None else None,
                "drop": float(smooth[i_peak] - smooth[i_pause]) if i_pause is not None else float("nan"),
                "height": rise["height"], "scatter": rise["scatter"]}

    def auto_fit_first_drop(self, drop, Cf):
        """``Auto`` with ``Model zero: first drop``: the tip on the peak,
        ``fit end`` where the first drop pauses, ``background end``
        ``DROP_BEFORE`` ahead of the peak; Xc as the distance the front covers
        during the drop and Gc as the value whose peak strength is its size;
        then the fit, which also moves the tip.  Tries the other side of the
        fault when sigma_xx or sigma_yy are ticked."""
        t = self._time()
        tip, end = drop["t_peak"], drop["t_pause"]
        left = max(tip - DROP_BEFORE, float(t[0]))
        self.x_base = None                                    # the background window: record start .. left line
        self.set_lines([left, tip, end])
        Xc = max(Cf * (end - tip), 1e-6)
        Gc = cohesive_gamma(max(drop["drop"], 1e-3), Xc, Cf, self.C_s, self.C_d, self.nu, self.E)
        self.Xc.set(float(Xc))
        self.Gc.set(float(Gc) if np.isfinite(Gc) and Gc > 0 else 1.0)
        span = end - left
        self.axs[0].set_xlim(max(left - 2 * span, float(t[0])), min(end + 2 * span, float(t[-1])))
        self.update_plot()
        print(f"Auto: Cf={Cf:.0f} m/s, peak at {tip:.6f} s, first drop of {drop['drop'] / 1e6:.3f} MPa pausing "
              f"{(end - tip) * 1e6:.0f} us later; start Xc={self.Xc.get():.3g} m, Gc={self.Gc.get():.3g} J/m^2")
        start = (self.Gc.get(), self.Xc.get(), self.current_line_positions())
        result = self.fit_parameters()
        if result is not None and set(self.fit_components()) & {"xx", "yy"}:
            first = (result, self.y.get(), self.Gc.get(), self.Xc.get(), self.current_line_positions())
            self.y.set(-first[1]), self.Gc.set(start[0]), self.Xc.set(start[1]), self.set_lines(start[2])
            other = self.fit_parameters()
            if other is None or not other.fun < first[0].fun:
                self.y.set(first[1]), self.Gc.set(first[2]), self.Xc.set(first[3]), self.set_lines(first[4])
                self.update_plot()
                result = first[0]
            else:
                result = other
        return result

    def auto_fit_above_background(self, rise, Cf):
        """``Auto`` with the model's zero at the background: the tip on the
        maximum above the background, ``fit end`` where the trace falls back to
        it (what lies below is left out), ``background end`` well before the
        rise; Xc as the distance the front covers while the stress falls back
        and Gc as the value whose peak strength is the height; then the fit,
        which also moves the tip by up to the time the stress takes to fall
        back.  Tries the other side of the fault when sigma_xx or sigma_yy
        are ticked."""
        t = self._time()
        dt = float(np.median(np.diff(t)))
        tip = rise["t_peak"]
        if self.onset_mode() and rise.get("t_shoulder") is not None:
            tip = rise["t_shoulder"]                          # the peak's end: where the record starts to fall
        fall = (rise["t_back"] - tip) if rise["t_back"] is not None else max(tip - rise["t_rise"], 20 * dt)
        fall = max(fall, 5 * dt)
        end = min(tip + fall, float(t[-1]))
        left = max(tip - max(6 * fall, 3 * (tip - rise["t_rise"]), 1e-4), float(t[0]) + 0.1 * (tip - float(t[0])))
        self.x_base = None                                    # the background window: record start .. left line
        self.set_lines([left, tip, end])
        Xc = max(Cf * fall, 1e-6)
        Gc = cohesive_gamma(rise["height"], Xc, Cf, self.C_s, self.C_d, self.nu, self.E)
        self.Xc.set(float(Xc))
        self.Gc.set(float(Gc) if np.isfinite(Gc) and Gc > 0 else 1.0)
        self.axs[0].set_xlim(max(left - 0.3 * (end - left), float(t[0])), min(end + (end - left), float(t[-1])))
        self.update_plot()
        print(f"Auto: Cf={Cf:.0f} m/s, peak at {tip:.6f} s, {rise['height'] / 1e6:.3f} MPa above the background, back "
              f"to it after {fall * 1e6:.0f} us; start Xc={self.Xc.get():.3g} m, Gc={self.Gc.get():.3g} J/m^2")
        start = (self.Gc.get(), self.Xc.get(), self.current_line_positions())
        self.x_onset = None                                   # fitted afresh (from the window start)
        result = self.fit_parameters(tip_range=fall)
        if result is not None and set(self.fit_components()) & {"xx", "yy"}:
            first = (result, self.y.get(), self.Gc.get(), self.Xc.get(), self.current_line_positions())
            self.y.set(-first[1]), self.Gc.set(start[0]), self.Xc.set(start[1]), self.set_lines(start[2])
            other = self.fit_parameters(tip_range=fall)
            if other is None or not other.fun < first[0].fun:
                self.y.set(first[1]), self.Gc.set(first[2]), self.Xc.set(first[3]), self.set_lines(first[4])
                self.update_plot()
                result = first[0]
            else:
                result = other
        return result

    def model_speed(self, speed) -> tuple:
        """``(Cf, note)``: a measured rupture speed moved, when needed, to where a
        steady model exists (``CF_LIMIT`` inside the nearer range), with a note
        saying so ('' when the speed is used as it is)."""
        speed = abs(float(speed))
        c_r = rayleigh_speed(self.C_s, self.C_d)
        low, high = CF_LIMIT * c_r, self.C_s / CF_LIMIT           # the edges of the two ranges facing the gap
        top = CF_LIMIT * self.C_d
        choice = self.model_choice()
        if choice == "sub-Rayleigh":                              # the Model box: that model's range only
            return (speed, "") if speed <= low else (low, (
                f"sub-Rayleigh model chosen, {speed:.0f} m/s is above its range: "
                f"Cf kept at {CF_LIMIT:g} C_R = {low:.0f} m/s"))
        if choice == "supershear":
            if high <= speed <= top:
                return speed, ""
            return (high, (f"supershear model chosen, {speed:.0f} m/s is below its range: "
                           f"Cf kept at C_s / {CF_LIMIT:g} = {high:.0f} m/s")) if speed < high else (top, (
                f"supershear model chosen, {speed:.0f} m/s is above C_d = {self.C_d:.0f} m/s: "
                f"Cf kept at {CF_LIMIT:g} C_d = {top:.0f} m/s"))
        if speed <= low or high <= speed <= top:
            return speed, ""
        if speed > top:
            return top, f"above C_d = {self.C_d:.0f} m/s: Cf kept at {CF_LIMIT:g} C_d (supershear model)"
        if speed - low <= high - speed:
            return low, (f"between C_R = {c_r:.0f} and C_s = {self.C_s:.0f} m/s, where no steady solution exists: "
                         f"Cf kept at {CF_LIMIT:g} C_R (sub-Rayleigh model)")
        return high, (f"between C_R = {c_r:.0f} and C_s = {self.C_s:.0f} m/s, where no steady solution exists: "
                      f"Cf kept at C_s / {CF_LIMIT:g} (supershear model)")

    def model_choice(self) -> str:
        """The Model box of a stress record (see ``MODELS``); 'auto' for a record in volts."""
        choice = self.model_var.get() if self.stress_mode else MODELS[0]
        return choice if choice in MODELS else MODELS[0]

    def keep_to_model(self) -> None:
        """With a model chosen in the Model box, ``Cf`` stays in that model's
        speed range: a value outside it is moved to the nearest edge, with a
        note in the result line."""
        if self.model_choice() == MODELS[0]:
            return
        try:
            speed = abs(float(self.Cf.get()))
        except (tk.TclError, ValueError):
            return
        if speed <= 0:
            return
        Cf, why = self.model_speed(speed)
        if why:
            self.Cf.set(Cf)
            self.auto_note = f"Model: {why}"

    def on_model_selected(self, event=None):
        """The Model box changed: ``Cf`` is taken again from the measured speed
        (Pick Arrivals, or the fronts at gauges of the same kind; the value in
        the box when there is none) and kept to the chosen model's range."""
        speed = self.estimate_rupture_speed() if self.stress_mode else None
        Cf, why = self.model_speed(speed if speed else self.Cf.get())
        self.Cf.set(Cf)
        self.auto_note = f"Model: {why}" if why else f"Model {self.model_choice()}: Cf = {Cf:.0f} m/s"
        self.update_plot()

    def auto_fit(self):
        """A starting point for a stress record, then the fit.

        ``Cf`` from :meth:`estimate_rupture_speed`, moved by :meth:`model_speed`
        to where a steady model exists (the value in the box when there is
        nothing to estimate from); the tip line on the selected sensor's sigma_xy maximum just
        before its front and ``fit end`` at the end of the initial rapid drop,
        so that the fit takes the weakening at the tip and leaves out the
        slower drop that follows; the left line (end of the background
        window) four drop durations before the tip; Xc as the
        distance the front covers during the drop and Gc as the value whose
        peak strength equals the size of the drop.  Returns what
        :meth:`fit_parameters` returns, or None when no front is found.
        """
        if not self.stress_mode:
            return None
        self.sync_gauge()
        name = self.selected_sensor() or self.channel_name(self.sensor_channels()["xy"]) or "this channel"
        if not self.channel_valid(self.sensor_channels()["xy"]):
            self.auto_note = f"Auto: sigma_xy of {name} is flagged not valid in this record; nothing changed"
            print(self.auto_note)
            self.result_var.set(self.result_text())
            return None
        found = self.front(self.sensor_channels()["xy"])
        if found is None or found["size"] <= 0 or abs(found["change"]) < CLEAR_FRONT * found["noise"]:
            what = ("the record is too short" if found is None else
                    f"its largest drop over 50 us is {abs(found['change']) / 1e6:.3f} MPa against a scatter of "
                    f"{found['noise'] / 1e6:.3f} MPa")
            self.auto_note = f"Auto: no clear front on {name} ({what}); nothing changed"
            print(self.auto_note)
            self.result_var.set(self.result_text())
            return None
        t = self._time()
        drop = self.first_drop(self.sensor_channels()["xy"]) if self.drop_mode() else None
        if self.drop_mode() and (drop is None or drop["t_pause"] is None or not drop["drop"] > 4 * drop["scatter"]):
            what = ("the record is too short" if drop is None else "the stress does not pause after its first drop"
                    if drop["t_pause"] is None else
                    f"its first drop is {drop['drop'] / 1e6:.3f} MPa against a scatter of {drop['scatter'] / 1e6:.3f} MPa")
            self.auto_note = f"Auto: no first drop to fit on {name} ({what}); nothing changed"
            print(self.auto_note)
            self.result_var.set(self.result_text())
            return None
        rise = self.rise_above_background(self.sensor_channels()["xy"]) if self.to_background() else None
        if self.to_background() and (rise is None or rise["height"] < 4 * rise["scatter"] or rise["height"] <= 0):
            what = ("the record is too short" if rise is None else
                    f"its maximum before the drop stands {rise['height'] / 1e6:.3f} MPa above the background, whose "
                    f"scatter is {rise['scatter'] / 1e6:.3f} MPa")
            self.auto_note = f"Auto: nothing above the background on {name} ({what}); nothing changed"
            print(self.auto_note)
            self.result_var.set(self.result_text())
            return None
        speed = self.estimate_rupture_speed()
        Cf, why = self.model_speed(speed if speed else self.Cf.get())
        if not speed:
            self.auto_note = "Auto: no rupture speed to take" + (f"; {why}" if why else "; Cf left as it was")
        else:
            self.auto_note = f"Auto: {self.cf_source} give {speed:.0f} m/s" + (f"; {why}" if why else "")
        self.Cf.set(float(Cf))
        if drop is not None:
            return self.auto_fit_first_drop(drop, Cf)
        if rise is not None:
            return self.auto_fit_above_background(rise, Cf)
        tip, end = found["t_peak"], found["t_end"]
        if end - tip < 5 * float(np.median(np.diff(t))):          # no measurable drop time: 0.1 ms
            end = min(tip + 1e-4, float(t[-1]))
        drop = end - tip
        left = max(tip - 4 * drop, float(t[0]) + 0.1 * (tip - float(t[0])))
        self.x_base = None                                        # the background window: record start .. left line
        self.set_lines([left, tip, end])
        Xc = max(Cf * drop, 1e-6)
        Gc = cohesive_gamma(found["size"], Xc, Cf, self.C_s, self.C_d, self.nu, self.E)       # tau_p = size
        self.Xc.set(float(Xc))
        self.Gc.set(float(Gc) if np.isfinite(Gc) and Gc > 0 else 1.0)
        margin = 0.5 * (end - left)
        self.axs[0].set_xlim(max(left - margin, float(t[0])), min(end + 2 * margin, float(t[-1])))
        self.update_plot()
        print(f"Auto: Cf={Cf:.0f} m/s, tip at {tip:.6f} s, drop over {drop * 1e6:.0f} us of {found['size'] / 1e6:.3f} MPa; "
              f"start Xc={self.Xc.get():.3g} m, Gc={self.Gc.get():.3g} J/m^2")
        start = (self.Gc.get(), self.Xc.get())
        result = self.fit_parameters()
        if result is not None and set(self.fit_components()) & {"xx", "yy"}:
            # sigma_xx and sigma_yy change sign with the side of the fault: try the other one, keep the better
            first = (result, self.y.get(), self.Gc.get(), self.Xc.get())
            self.y.set(-first[1]), self.Gc.set(start[0]), self.Xc.set(start[1])
            other = self.fit_parameters()
            if other is None or not other.fun < first[0].fun:
                self.y.set(first[1]), self.Gc.set(first[2]), self.Xc.set(first[3])
                self.update_plot()
                result = first[0]
            else:
                result = other
        return result

    # ----------------------------------------------------------------- save
    def collect_results(self):
        x0, x1, x2 = self.current_line_positions()
        self.x_lim_min, self.x_lim_max = (float(v) for v in self.axs[0].get_xlim())
        results = self.fit_parameters_dict(x0, x1, x2)
        if self.stress_mode or self.medium_source == "experiment":
            results.update(self.fit_context())
        if self.filtering:                                 # the trace was fitted filtered: reopening filters it again
            results["filter_window"] = int(self._filter_window_length())
        return results

    def fit_context(self) -> dict:
        """What the parameters were fitted to and with: the channel's name (the
        sensor's ``sigma_xy`` channel for a stress record, with the ``sensor``
        itself), the record's unit,
        the elastic medium, the components fitted together and the start of
        the background window ``x_base`` (stress records), the ``model`` in
        use at this Cf (``sub-Rayleigh`` or ``supershear``), the Model box's
        setting ``model_choice`` (stress records) and the peak
        strength ``tau_p`` (Pa) that Gc and Xc imply there."""
        gauge = int(self.strain_gauge.get())
        if self.stress_mode:
            gauge = self.sensor_channels(gauge)["xy"]
        context = {"channel": self.channel_name(gauge), "unit": self.record_unit(self.strain_block(self.event)),
                   "E": float(self.E), "nu": float(self.nu), "C_s": float(self.C_s), "C_d": float(self.C_d)}
        if self.selected_sensor():
            context["sensor"] = self.selected_sensor()
        if self.stress_mode:
            context["x_base"] = self.baseline_window(self._time(), self.current_line_positions())[0]
            context["reference"] = self.reference_var.get()
            context["model_choice"] = self.model_choice()
        if self.stress_mode and self.fit_components():
            context["fit_components"] = self.fit_components()
        if self.cf_source:
            context["Cf_source"] = self.cf_source
        if self.onset_mode() and self.x_onset is not None:
            context["x_onset"] = float(self.x_onset)
        regime = rupture_regime(self.Cf.get(), self.C_s, self.C_d)
        if regime:
            context["model"] = regime
        tau_p = cohesive_tau_p(self.Gc.get(), self.Xc.get(), self.Cf.get(), self.C_s, self.C_d, self.nu, self.E)
        if np.isfinite(tau_p):
            context["tau_p"] = float(tau_p)
        return context

    def fit_parameters_dict(self, x0, x1, x2) -> dict:
        return {
            'Cf': self.Cf.get(),
            'y': self.y.get(),
            'Xc': self.Xc.get(),
            'Gc': self.Gc.get(),
            'x_min': x0,
            'x_tip': x1,
            'x_max': x2,
            'x_lim_min': self.x_lim_min,
            'x_lim_max': self.x_lim_max,
            'strain_gauge': int(self.strain_gauge.get()),
        }

    def save_parameters(self):
        """Save the current parameters to the event data, with those of every
        other sensor of a stress record kept in this window (``sensors``)."""
        if len(self.vlines) < 3:
            return
        results = self.collect_results()
        if self.shown_sensor:
            states = {name: dict(state) for name, state in self.sensor_states.items()}
            states[self.shown_sensor] = dict(results)
            results['sensors'] = {name: states[name] for name in self.sensors() if name in states}
        self.save_results(results)
        print(f"Saved parameters for event {self.event_idx}: {results}")
