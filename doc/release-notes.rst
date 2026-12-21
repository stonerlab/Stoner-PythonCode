Release notes
=============

0.12.1
------

- Load TDI Format 2.0 files with unrecognised metadata values. Stoner keeps
  those values as text and warns with the affected metadata path.
- Save actual metadata entries and preserve masked cells and fully masked
  rows when saving and reloading TDI Format 2.0 files.

0.12.0
------

Stoner 0.12.0 moves measurement storage to pandas and xarray and introduces
plotting and fitting accessors for data and images. These notes describe the
cumulative changes since 0.11.6. See :doc:`UserGuide/upgrade` for call-by-call
migration and :doc:`UserGuide/install` for installation instructions.

Python and dependencies
~~~~~~~~~~~~~~~~~~~~~~~

- Python 3.12 or newer is required, up from 3.11 in 0.11.6. Use a new
  environment when upgrading from Python 3.11.
- pandas now requires version 2.2 or newer. xarray 2024.10 or newer and
  stonerplots 1.9.8 or newer are required dependencies. NumPy 2.0 remains the
  minimum. The Mayavi extra and the bundled plotting templates were removed.

Storage, masks and selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``Data.data`` exposes a pandas DataFrame. ``ImageFile.image`` and
  ``ImageStack.stack`` expose xarray Datasets. Use ``Data``, ``ImageFile`` and
  ``KerrImageFile`` in place of the removed ``DataArray``, ``ImageArray`` and
  ``KerrArray`` subclasses. Use ``d.column(1)`` or ``d.to_numpy()[:, 1]`` for
  numerical column access.
- Stoner operations and masked ``to_numpy()`` exports apply exclusions.
  Native pandas and xarray calculations use their own rules. ``to_numpy()``
  gives a detached numerical copy. Use ``edit_numpy()``, ``edit_pandas()``
  or ``edit_xarray()`` to commit an edit to the owner, and ``export_storage()``
  for lossless interchange with masks and typed metadata. Stacks store
  calibrated frame coordinates and exclude padding around smaller frames.
- Column selectors resolve every match at the first successful stage, including
  duplicate exact headers. Use ``d.find_col(selector, first=True)`` when the
  first match is intended. Scalar consumers reject ambiguous selectors. Column
  roles and saved ``setas`` views follow structural edits.
- ``Data.head()`` and ``Data.tail()`` give independent previews with masks,
  roles and metadata. Supported ``where=`` arguments, such as those on
  ``d.fit.curve_fit()``, ``im.mean()`` and ``stack.average()``, select values
  for one operation without replacing the owner's mask.

Plotting and fitting
~~~~~~~~~~~~~~~~~~~~

- Replace ``d.plot_xy(...)`` and other top-level plotting methods with
  ``d.plot()`` or named methods such as ``d.plot.line()`` and
  ``d.plot.surface()``. Use ``x=`` and ``y=`` for coordinates. Drawing returns
  the primary Matplotlib Axes. Use ``ax.figure.savefig()`` to save and
  ``d.plot.show()`` to display. Replace ``d.annotate_fit()`` with
  ``d.plot.annotate_fit()``. See :doc:`UserGuide/plot_migration`.
- The plotting accessor includes mask-aware statistical and field plots,
  callable Matplotlib formatting properties, and stonerplots styles,
  offsets, panels and secondary axes. ``PlotFolder.plot()`` paginates member
  plots. Use ``folder.each.plot.line()`` for explicit bulk drawing.
- ``Data.fit`` and ``folder.each.fit`` provide named fitting algorithms and
  registered model shortcuts such as ``d.fit.linear()``. Calling
  ``d.fit(model, ...)`` uses lmfit by default. ``make_model`` and ``register_model``
  populate the shared registry. ``FitOutput`` provides string-valued output
  choices. Accessor calls use ``x=`` and ``y=``. Direct methods such as
  ``d.lmfit()`` continue to accept ``xcol=`` and ``ycol=``.

Image plotting, regions and background correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``ImageFile.plot`` draws calibrated images, meshes, contours and histograms
  and returns Matplotlib Axes. The separate ``ImageFile.imshow()`` method
  returns a Figure. See :doc:`UserGuide/image_plotting`.
- ``ImageFile.roi`` provides reusable, serialisable regions and interactive
  rectangle and polygon selection. The current region applies to image means
  and histograms. An explicit ``where=`` overrides it, and ``ROI.all()`` uses
  the whole image subject to exclusions. See :doc:`UserGuide/image_roi`.
- ``ImageFile.fit`` estimates plane and quadratic backgrounds from reference
  regions. Use a fit report to evaluate or flatten over the matching image
  grid. These operations give independent results with retained calibration
  and exclusions. ``level_image()`` remains available as a separate
  directional correction. See :doc:`UserGuide/image_fitting`.

Scientific results and file handling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``Data.mean()`` computes the normalised inverse-variance weighted mean and
  propagates independent input uncertainties using the same selected rows and
  normalised weights. Both results respect masks and bounds. With equal
  uncertainties, values 2, 4 and 6 now give a mean of 4.
- Fitting INI files forward CSV layout settings. ``data_line`` selects
  zero-based numbering, while older configurations using ``start_line``
  retain their one-based numbering. See :doc:`UserGuide/fitting_configuration`.
- TDI 2.0 metadata is read as literal values, including ``None``, ``nan``
  and infinities. Use literal metadata in place of expressions. Boolean TIFFs
  retain 0/1 pixels and Boolean dtype metadata under Pillow 13, and legacy
  packed RGBX TIFFs remain readable. Kerr OCR uses the bundled English data
  when ``TESSDATA_PREFIX`` is unset.
- Attocube and MAXIMUS stack frame access avoids copying pixel data just to
  expose metadata. Sparse Rigaku header handling and interactive cursor
  callback cleanup were corrected.

Documentation and examples
~~~~~~~~~~~~~~~~~~~~~~~~~~

The user guide is organised by task. Its runnable examples and the bundled
analysis scripts use the current plotting, fitting and storage APIs.

0.12.0rc1 (2026-12-19)
----------------------

The `first release candidate <https://github.com/stonerlab/Stoner-PythonCode/releases/tag/v0.12.0rc1>`_
exercised the frozen API and the separate Conda release-candidate label. Its
release record includes the validation results and package links.

0.12.0b1 (2026-11-10)
---------------------

The first 0.12 beta locks the documented API established by the eight alpha
releases. The series remains 0.12. Bug fixes, documentation and small compatible
additions may follow during beta; breaking API changes are excluded. Release
candidates will freeze additions too. See :doc:`UserGuide/upgrade` for the
cumulative migration from 0.10/0.11, including native pandas/xarray storage,
column-selection rules and the plotting/fitting accessors.

Direct Data fitting methods and their existing coordinate keywords, legacy
``ImageFile.imshow`` with its Figure return, and the separate ``level_image``
algorithm remain supported throughout 0.12 beta and RC. This release introduces
no new deprecation warnings or removal deadline for those interfaces. Accessor
plotting continues to return Axes. ROI and image-fit records retain version 1.

Since 0.12.0a8, the user guide has been reorganised around practical workflows
and its examples audited against the current API. Developer documentation now
lives under ``doc/development``; reusable maintenance guidance remains under
``maintenance``. Completed implementation reports have been removed.

Scientific loaders, metadata lookups, selection, fitting, plotting and maintenance
utilities have been refactored to resolve the Codacy backlog. Regression coverage
preserves their scientific contracts. Sparse Rigaku header construction and
interactive cursor callback cleanup are corrected. GenX now reports expected
column-selection errors while allowing unexpected internal failures to propagate.

Existing limits remain: headless tests do not establish live GUI/backend coverage;
ROI does not imply folder/stack-wide selection; image fitting does not add in-place
or folder-wide correction. Facility-specific multi-region MAXIMUS and alternative
SPC layouts still require representative exports and authoritative specifications.

0.12.0a8 (2026-10-31)
---------------------

``ImageFile.fit`` completes the planned image-accessor alpha sequence. Callable
lmfit fitting and registered ``plane``/``quadratic_surface`` shortcuts estimate
backgrounds from current or explicit ROI selections. ``evaluate(report)`` and
``flatten(report)`` apply a captured model over the entire matching grid, returning
independent float64 images with preserved calibration and exclusions. Raw intensity
units are retained without clipping or normalisation. ``BackgroundReference``
selects zero or the weighted reference-region mean; a finite numeric level is
also accepted.

The joint quadratic includes its x*y cross-term. Conditioned built-in fits and
an analytic Jacobian provide stable predictions for offset coordinates. Native
ModelResult reports retain their free-parameter covariance convention; physical
coefficients and fully transformed covariance are returned by FIT and the frozen
``report.image_fit`` context. All six FitOutput modes are supported. Successful
ordinary fits record versioned provenance; combined correction preserves its source.

``make_model(independent_vars=("x", "y"))`` extends the shared registry/decorator
for custom surfaces, including two-coordinate guessers. Declared capabilities
support contextual completion without constructing factories. Existing Data
fitting models and its explicit multidimensional curve_fit path are retained.
Legacy ``level_image`` remains a separate directional algorithm. In-place and
folder-wide image correction remain deferred. See :doc:`UserGuide/image_fitting`
for uncertainties, constraints, replay, extrapolation and covariance conventions.

0.12.0a7 (2026-10-31)
---------------------

``ImageFile.roi`` manages handle-local current regions independently of pixels,
exclusions and scientific metadata. Immutable ``Stoner.ROI`` descriptions support
boxes, circles, ellipses, polygons, exact labelled Boolean masks, whole-domain
selection, combinations and versioned JSON replay. Geometry defaults to local
pixel coordinates; native mode captures unit labels and uses stored separable
coordinates without resampling. Boxes are half-open; other shape edges are included.

``image.mean()`` and ``image.plot.hist()`` use current ROI by default. Explicit
``where`` overrides it, and ``where=ROI.all()`` bypasses it while retaining
scientific exclusions and validity checks. Whole-image rendering retains its
default; ``image.plot.roi()`` draws exact cell-edge outlines with Axes returns.
Other operations retain existing selection behaviour.

Interactive rectangle/polygon selection commits on acceptance and preserves the
old ROI on cancellation. Crops and geometric transforms mark inherited current
ROI stale; clear or reselect before using it. Value-only edits preserve state;
clone/deepcopy/pickle retain independent state. Image storage/save-load does not
implicitly persist operational ROI. Folder/stack-wide selection, ROI extraction
conveniences and ImageFile fitting remain future work. See
:doc:`UserGuide/image_roi` for boundaries, defaults, replay and GUI validation limits.

0.12.0a6 (2026-10-30)
---------------------

``ImageFile.plot`` now provides callable image display, explicit ``image``,
``imshow``, ``pcolormesh``, ``contour`` and ``hist`` methods with Axes returns,
shared styles/layout contexts and live property forwarding consistent with
``Data.plot``. Native calibrated coordinates are preserved; non-uniform grids
use meshes. Exclusions, finite-value checks and explicit Boolean/labelled
selections affect rendering without changing scientific pixels or metadata.
``CoordinateMode`` supplies native/pixel choices alongside supported strings.
Legacy ``ImageFile.imshow`` retains its Figure return. ROI management and image
fitting remain future milestones. See :doc:`UserGuide/image_plotting`.

0.12.0a5 (2026-10-30)
---------------------

``folder.each.fit`` now supports the callable lmfit default, explicit algorithms
and registered-model shortcuts. Calls preserve member order, result collection,
metadata storage and existing serial/thread/process controls. Custom shortcut
definitions are transferred to workers without changing their global registries.
Unsupported definition transfer has an explicit diagnostic and cleans up the
operation's pool. See :doc:`UserGuide/fitting_folders`.

Internal extrapolation and hysteresis helpers now use ``Data.fit``. Shared
fitting preparation also accepts ordinary integer Y-column selectors instead
of treating them as array containers.

``Data.fit`` now provides owner-bound fitting with ``x`` and ``y`` column
selectors. ``d.fit(model, ...)`` defaults to lmfit; registered-model shortcuts
such as ``d.fit.linear(...)`` use the same algorithm. Explicit ``lmfit``,
``curve_fit``, ``odr``, ``differential_evolution`` and ``polyfit`` methods preserve
their existing options and returns. Direct fitting methods remain available.

Documentation, runnable examples and analysis scripts now use ``Data.fit`` and
``folder.each.fit``. Fitting coordinate keywords on these accessors are ``x``
and ``y``. Model/decorator examples also demonstrate registered shortcuts.

The accessor provides model-name completion, a live read-only ``models`` view,
and fresh model state for each fit. Saved shortcuts resolve the current
registration. See :doc:`UserGuide/fitting_registry` and :doc:`fit-shortcuts`.

Differential evolution now resolves explicitly selected coordinate columns before
calculating fit statistics, fixing a failure for named X-column selectors.

Fitting models now have a process-local registry with snake_case keys. The
existing ``make_model`` decorator registers generated classes and supports named
registration and explicit replacement; ``register_model`` supports handwritten
model subclasses and named factories. Existing model imports and fitting
metadata prefixes are retained. The registry supplies the ``Data.fit`` shortcuts.

``Stoner.enums.FitOutput`` provides string-valued choices for the six common
fitting outputs. Existing strings, defaults and algorithm-specific returns
remain supported. See :doc:`UserGuide/fitting_registry`.

Fit annotations now belong to the plotting accessor: replace
``data.annotate_fit(model, ...)`` with ``data.plot.annotate_fit(model, ...)``.
The method still returns the same ``Data`` object after drawing and returns
formatted parameter text with ``text_only=True``. It uses the accessor's recent
live axes or an explicit ``ax=`` target and never creates a figure.

Column selectors now return all matches at the first successful matching stage:
exact header equality, then case-sensitive whole-header glob matching when the
string contains glob syntax, otherwise literal substring matching, and finally
regular-expression search. Compiled patterns explicitly request regex matching
and preserve their flags. Exact duplicate names select every occurrence.

Use ``data.find_col(selector, first=True)`` to deliberately choose the first
resolved column. Numeric strings remain names, and ``force_list=True`` retains
list results. Methods requiring one coordinate or observation reject ambiguous
explicit selections; general curve fitting retains multiple predictors and
independent dependent channels. Renaming and mapping-row append apply to all
selected columns. The native ``data.data`` DataFrame retains pandas lookup and
alignment semantics.

Column descriptions now use one immutable owner schema, with shared role parsing
and grouping for bound and detached ``setas`` objects. Saved role/header views
follow structural edits; cloned descriptions remain independent. Role changes
validate before commit, and uncertainty columns in later x groups use absolute
positions consistently. Intelligent defaults do not become stored assignments.
Fitted results now re-enter the same owner boundary, keeping native DataFrame
headers consistent with the column schema.

Column ownership retains the composed schema and ordinary pandas columns.
The custom Index prototype remains isolated: native pandas transforms do not
automatically transport Stoner IDs, roles, masks or typed metadata. Use Stoner
structural operations or lossless ``DataStorage`` interchange. The column
selection guide now includes a runnable duplicate-channel example with
explicit first selection, saved views and mask-preserving repetition.

Version 0.12.0a4 (2026-10-26)
--------------------------------

This fourth alpha adds convenient Matplotlib properties to the plotting
accessor, simplifies the User Guide and fixes CSV configuration for fitting.
Python and dependency requirements are unchanged from 0.12.0a3.

After drawing, properties such as ``data.plot.xlabel = "Field / T"`` resolve
against the recent live Axes, then its Figure. Reading a property returns a
callable proxy: ``data.plot.xlabel()`` retrieves its value, while
``data.plot.title("Run", loc="left")`` supports additional setter arguments.
Explicit ``.get(...)`` and ``.set(...)`` calls handle more complex signatures.
Existing accessor attributes retain precedence. Property access does not create
a figure, and the plotting methods retain their Axes return values.

The data, plotting and curve-fitting guides now start with practical examples
and link to shorter pages organised by task. Outdated embedded video tutorials
have been removed. Documentation samples and analysis scripts use the plotting
properties where appropriate, retaining explicit Axes for individual panels and
artist-specific controls. Cached example figures are retained.

Fitting INI files now forward CSV layout settings to the registered CSV loader,
fixing `issue #41 <https://github.com/stonerlab/Stoner-PythonCode/issues/41>`_.
``header_line``/``data_line`` use zero-based row numbers, while configurations
using historical ``start_line`` without ``data_line`` retain one-based
``header_line``/``start_line`` numbering. ``separator`` remains a fallback for
both delimiters; explicit modern settings and Python loader keywords take
precedence. Omitted settings retain the loader defaults. See
:doc:`UserGuide/fitting_configuration` for headerless input, delimiter detection,
legacy options and examples.

Version 0.12.0a3 (2026-10-25)
--------------------------------

This third alpha extends the plotting accessor and requires stonerplots 1.9.8
or newer. Python, pandas/xarray storage and the Axes return contracts are
unchanged from the previous alpha.

Boolean TIFF saving now converts pixels explicitly for Pillow 13's stricter
mode validation, preserving 0/1 values and Boolean dtype metadata. Test
environments require modern pytest-xdist/pytest-forked releases to avoid
pre-collection failures with current Python/pytest combinations.

``Data.plot.style`` now accepts comma-separated style names and ``extra``
rcParams overrides, with the same precedence and default styles as
``SavedFigure``. Native dictionaries, mixed style lists and ``after_reset``
remain supported. Settings are restored on exit without figure lifecycle actions.

``Data.plot.OffsetPlots`` and ``Stoner.plot.OffsetPlots`` directly expose the
upstream context for additive linear offsets or multiplicative logarithmic
offsets, including complete error bars. Source measurements remain unchanged.
See :ref:`plotting-offsets`.

``Data.plot.DoubleXAxis`` and ``DoubleXYAxis`` (also exported by ``Stoner.plot``)
complement ``DoubleYAxis``. They yield a secondary Axes with an independent top
X scale sharing Y, or independent top X/right Y scales respectively. The
required stonerplots version is now 1.9.8; see :ref:`plotting-double-axes`.

The repository analysis scripts now use the plotting accessor, explicit
Matplotlib axes and mask-preserving numerical edits. Standalone scripts have
import-safe callable entry points and documented input requirements. Regression
coverage includes the bundled transport, PCAR, VSM, BNL, diffraction and image
data, with controlled fringe/XMCD/GenX inputs. The GenX loader's host interface
is exercised separately from the external application's interactive UI.
The PCAR INI files retain their CSV layout reference. Forwarding those entries
through the configuration helper remains deferred under
`issue #41 <https://github.com/stonerlab/Stoner-PythonCode/issues/41>`_;
direct CSV loader layout controls remain available.

Version 0.12.0a2 (2026-10-18)
--------------------------------

This second alpha introduces a breaking redesign of the plotting API and keeps
the pandas/xarray storage model from 0.12.0a1. Existing scripts using the legacy
plotting methods and templates need the migration changes below. Python 3.12 or
newer and stonerplots 1.9.6 or newer are required.

Plotting API (breaking changes)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Data.plot`` is now a callable accessor: ``ax = data.plot()`` retains scientific
column-role and uncertainty inference, while named methods such as
``data.plot.line()``, ``surface()``, ``vector3d()``, ``hist()`` and ``kde()`` select
an explicit plot type. Drawing always returns the primary Matplotlib Axes.
Showing and saving are explicit; returned Axes provide native formatting methods.
Selections honour Stoner exclusions and leave measurements, roles and metadata
unchanged. Direct Matplotlib/SciPy implementations keep these scientific rules
independent of pandas' plotting backend.

Stoner requires stonerplots 1.9.6 or newer for styles, tick formatters, panels,
stacked plots, double Y axes, insets and saving contexts. These are available from
the accessor with the normal ``from Stoner import Data`` import. Drawing inherits
the caller's style; no legacy template is applied implicitly. Journal styles can
differ visibly from the removed template stylesheets.
Fitting examples use Matplotlib's bundled DejaVu Sans for portable mathematical
annotations instead of relying on the platform's preferred sans-serif font.

``PlotFolder.plot`` now paginates with stonerplots and returns primary Axes in
member order. ``folder.figures`` inspects recent live pages. Named bulk drawing
is available through ``folder.each.plot.line(...)`` and runs serially even when
multiprocessing/threading is enabled. Ordinary bulk plotting does not add
diagnostic metadata; explicit ``_return`` retains result storage.
Failed pages are closed and their members' previous plotting targets restored;
earlier completed pages remain available.

The old top-level drawing/layout methods, PlotMixin, template classes and broad
pyplot/Axes/Figure proxies have been removed. Replace ``data.fig`` with
``ax.figure``, ``data.labels`` with ``data.plot.labels`` and formatting assignments
with native Axes methods. Independent numerical ``Data.griddata`` and image
display APIs remain available. The unused Mayavi extra has been removed.

See :doc:`UserGuide/plotfile` for current examples, selection/mask semantics and
the call-by-call migration guide. Supported Python versions remain 3.12–3.14;
the storage migration's pandas/xarray requirements are unchanged.

Scan frame access
~~~~~~~~~~~~~~~~~~~~

Accessing Attocube or MAXIMUS stack frames no longer exports their pixels and
exclusion masks merely to expose scan metadata. Saved frame handles retain their
identity through reordering, live common-header defaults and local overrides,
presentation attributes, masks, fill values and spatial calibration.

Documentation and maintenance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The plotting guide, runnable examples and retained plot cache describe the new
accessor and stonerplots contexts. The Read the Docs configuration initialises
headless Qt and Matplotlib before package imports. Repository maintenance and
storage handovers record the scientific contracts and validation evidence.
