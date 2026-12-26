---
html_theme.sidebar_secondary.remove: true
---

<!-- # EMHASS: Energy Management for Home Assistant

```{image} images/emhass_logo.png

```

Welcome to the documentation of EMHASS. With this package written in Python, you will be able to implement a real Energy Management System for your household. This software was designed to be easily configurable and with a fast integration with Home Assistant: <https://www.home-assistant.io/>

To get started go ahead and look at the installation procedure and usage instructions below.

```{toctree}
:caption: 'Contents:'
:maxdepth: 2

intro.md
publish_data.md
passing_data.md
differences.md
advanced_math_model.md
forecasts.md
mlforecaster.md
mlregressor.md
thermal_model.md
thermal_battery.md
battery_identification.md
study_case.md
config.md
emhass.md
develop.md
```

# Indices and tables

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search` -->

<!-- **Proposed Sections (Top Navigation):**

* **🏠 Home:** The new landing page.
* **🚀 Getting Started:** Installation context and a quick study case.
* *Files:* `intro.md`, `differences.md`, `study_case.md`

* **⚙️ Configuration:** How to configure and run it.
* *Files:* `config.md`, `passing_data.md`, `publish_data.md`

* **🧠 Core Concepts:** How the optimization and forecasting works.
* *Files:* `advanced_math_model.md`, `forecasts.md`, `mlforecaster.md`, `mlregressor.md`

* **🔥 Thermal Integration:** Specifics on thermal models.
* *Files:* `thermal_model.md`, `thermal_battery.md`

* **💻 Reference:** API and Development.
* *Files:* `emhass.md`, `develop.md` -->

```{image} images/logo_docs.png
:alt: EMHASS
:width: 700px
:align: center
```

# <h1 align="center">Energy Management for Home Assistant</h1>

<p align="center">
  <a style="text-decoration:none" href="https://pypi.org/project/emhass/">
    <img alt="PyPI - Version" src="https://img.shields.io/pypi/v/emhass">
  </a>
  <a style="text-decoration:none" href="https://anaconda.org/channels/davidusb/packages/emhass/overview">
    <img alt="Conda - Version" src="https://img.shields.io/conda/v/davidusb/emhass">
  </a>
  <a style="text-decoration:none" href="https://github.com/davidusb-geek/emhass/actions">
    <img alt="EMHASS GitHub Workflow Status" src="https://github.com/davidusb-geek/emhass/actions/workflows/publish_docker.yaml/badge.svg?event=release">
  </a>
  <a style="text-decoration:none" href="https://github.com/davidusb-geek/emhass/blob/master/LICENSE">
    <img alt="GitHub" src="https://img.shields.io/github/license/davidusb-geek/emhass">
  </a>
  <a style="text-decoration:none" href="https://pypi.org/project/emhass/">
    <img alt="PyPI - Python Version" src="https://img.shields.io/pypi/pyversions/emhass">
  </a>
  <a style="text-decoration:none" href="https://pypi.org/project/emhass/">
    <img alt="PyPI - Status" src="https://img.shields.io/pypi/status/emhass">
  </a>
  <a style="text-decoration:none" href="https://emhass.readthedocs.io/en/latest/">
    <img alt="Read the Docs" src="https://img.shields.io/readthedocs/emhass">
  </a>
    <a hstyle="text-decoration:none" ref="https://codecov.io/github/davidusb-geek/emhass" >
    <img src="https://codecov.io/github/davidusb-geek/emhass/branch/master/graph/badge.svg?token=BW7KSCHN90"/>
  </a>
  <a hstyle="text-decoration:none" ref="https://github.com/davidusb-geek/emhass/actions/workflows/codeql.yml" >
    <img src="https://github.com/davidusb-geek/emhass/actions/workflows/codeql.yml/badge.svg?branch=master&event=schedule"/>
  </a>
  <a style="text-decoration:none" href="https://sonarcloud.io/summary/new_code?id=davidusb-geek_emhass">
    <img alt="SonarQube security rating" src="https://sonarcloud.io/api/project_badges/measure?project=davidusb-geek_emhass&metric=security_rating">
  </a>
  <a style="text-decoration:none" href="https://sonarcloud.io/summary/new_code?id=davidusb-geek_emhass">
    <img alt="SonarQube security Vulnerabilities" src="https://sonarcloud.io/api/project_badges/measure?project=davidusb-geek_emhass&metric=vulnerabilities">
  </a>
  <a style="text-decoration:none" href="https://sonarcloud.io/summary/new_code?id=davidusb-geek_emhass">
    <img alt="SonarQube reliability" src="https://sonarcloud.io/api/project_badges/measure?project=davidusb-geek_emhass&metric=reliability_rating">
  </a>
  <a style="text-decoration:none" href="https://sonarcloud.io/summary/new_code?id=davidusb-geek_emhass">
    <img alt="SonarQube bugs" src="https://sonarcloud.io/api/project_badges/measure?project=davidusb-geek_emhass&metric=bugs">
  </a>
</p>

:::{container} text-center mb-3

<h3>Optimize your home energy usage automatically</h3>

<h4>Let's make a better use of energy!</h4>

EMHASS is a Python module designed to optimize your home energy interfacing with Home Assistant.

[🚀 Quick Start](quick_start) · [⚙️ Configuration](section_config) · [💻 API Reference](section_reference)

[🗣️ Community](https://community.home-assistant.io/t/emhass-an-energy-management-for-home-assistant/338126) · [🛠️ Issues](https://github.com/davidusb-geek/emhass/issues) · [🧩 Home Assistant Add-on](https://github.com/davidusb-geek/emhass-add-on)

[📁 Study cases](study_cases/index) · [🧑‍🍳 Cookbook](cookbook/index)
:::

<br>

::::{grid} 1 2 2 3
:gutter: 2

:::{grid-item-card} 💰 **Cost Optimization**
:link: advanced_math_model
:link-type: doc

Save money by scheduling loads during low-cost tariff periods or high PV production windows using Linear Programming.
:::

:::{grid-item-card} ☀️ **Solar Forecasting**
:link: forecasts
:link-type: doc

Integrate PV forecasts to make smarter decisions about when to charge your battery or run heavy appliances.
:::

:::{grid-item-card} 🤖 **Machine Learning**
:link: mlforecaster
:link-type: doc

Advanced load forecasting using scikit-learn models to predict your household's future consumption behavior.
:::

:::{grid-item-card} 🔥 **Thermal Models**
:link: thermal_model
:link-type: doc

Manage thermal inertia for water heaters and heat pumps effectively to act as thermal energy storage.
:::

:::{grid-item-card} 🔌 **Home Assistant**
:link: quick_start
:link-type: doc

Seamless integration. Retrieve sensor data directly from Home Assistant and publish optimized schedules back.
:::

:::{grid-item-card} 🏘️ **Several EMHASS, one home**
:link: study_cases/coordinated_home
:link-type: doc

Plan the house and a garage with its own EMHASS together, and keep every panel and breaker within its limit.
:::

:::{grid-item-card} 🐳 **Docker & Add-on**
:link: installation_methods
:link-type: doc

Run easily as a Home Assistant Add-on or a standalone Docker container.
:::

::::

:::{container} text-center mb-3

<h3>🚀 Under the Hood</h3>
The latest EMHASS core has been completely re-engineered for speed and stability.
:::

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} ⚡ **Turbocharged Performance**
:class-header: bg-light

The optimization engine has been rewritten using **CVXPY** and **vectorization**. Benchmarks show optimization times are **4-5x faster** (approx. 0.1s per iteration).
:::

:::{grid-item-card} 🏎️ **Next-Gen Solvers**
:class-header: bg-light

We have adopted **HiGHS** as the default: a state-of-the-art, open-source linear solver offering superior stability.
:::

:::{grid-item-card} 📦 **Simplified Deployment**
:class-header: bg-light

No more system-level dependencies! Because the new solver stack is bundled as Python wheels, the Docker image is lighter, and installation is more robust.
:::

:::{grid-item-card} 🏗️ **Modular Architecture**
:class-header: bg-light

The codebase now features a modular architecture with testable helper methods. This improves maintainability and code updates reliability.
:::

::::

:::{container} text-center mb-3

<h3>Quick overview of EMHASS</h3>
:::

![](./images/ems_schema.png)

:::{container} text-center mb-3

<h3>The EMHASS workflow</h3>
:::

![](./images/workflow.png)

:::{container} text-center mb-3

<h3>❤️ Acknowledgements & Inspirations</h3>

:::

We gratefully acknowledge the following projects that inspired this work or provide the critical foundations for our optimization engine:

* **OMEGAlpes**: For the initial inspiration on energy systems modeling and linear programming formulations. [Docs](https://omegalpes.readthedocs.io/)
* **CVXPY**: For the powerful, convex optimization modeling language that powers our new vectorized backend. [Website](https://www.cvxpy.org/)
* **HiGHS**: For the high-performance, open-source linear optimization solver now standard in EMHASS. [Website](https://highs.dev/)
* **skforecast**: For the robust machine learning framework used in our forecasting modules. [Docs](https://skforecast.org/)

```{toctree}
:hidden: true

section_getting_started
section_config
section_core
section_thermal
section_reference

```
