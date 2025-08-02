<a id="readme-top"></a>

<!-- [![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![Unlicense License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url] -->



<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://data-science.llnl.gov/dsc">
    <img src="images/DSC.png" alt="DSC Logo" width="300" height="243">
  </a>

  <h3 align="center">Lawrence Livermore National Laboratory Data Science Challenge Team 4</h3>

  <p align="center">
    Morgan Lavenstein Bendall, Seth Flucas, Garret Castro, Alec Overman, Bryan Yu
  </p>
</div>


<!-- ABOUT THE PROJECT -->
## About The Project

[![DSC Poster Screen Shot][product-screenshot]](https://example.com)

There are many exciting challenges being overcome within computer vision, one of those is amodal object completion. 
In short, we want to give computers the ability to maintain "object perminence," or in other words, understand that 
an object still exists even if it is obscured. 

Here's why this is important:
* If an object is being tracked and it becomes obscured, we don't want the computer to belive it's gone or has changed shape.
Instead, we want the computer to understand that the object is obscured.
* This has several applications within computer vision such as self driving cars and automated labs.

We can achieve this by training a Neural Netowrk to look at an obscured object, and complete its shape - essentially giving 
the model x-ray vision!

<!-- <p align="right">(<a href="#readme-top">back to top</a>)</p> -->



### Built With

The frame work we used to train the model was PyTorch

* [![PyTorch][pyTorch]][pytorch-url]



<!-- GETTING STARTED -->
## Getting Started

You can either run the code by using the .py file or run the .ipynb nodebook in Jupyter or Google Colab

### Prerequisites

If running on your own system: install the following dependencies
* pip
  ```sh
  pip install torch torchvision matplotlib av
  ```

### Installation

_Simply Clone the repository onto your own system_

* Clone the repo
   ```sh
   git clone https://github.com/Flucoreo/LLNL-DSC-2025-Team-4.git
   ```



<!-- CONTRIBUTING -->
## DSC Challenge Team 4

Morgan Lavenstein Bendall - Ph.D. Candidate, UC Merced - [LinkedIn](https://www.linkedin.com/in/morgan-lavenstein-bendall/) - mlavensteinbendall@ucmerced.edu, mebendall@gmail.com

Seth Flucas - Undergraduate Student, UC Merced - [LinkedIn](https://www.linkedin.com/in/sethflucas/) - sethflucas@gmail.com

Garret Castro - Undergraduate Student, UC Merced - [LinkedIn](https://www.linkedin.com/in/garret-castro/) - garretcastro0728@gmail.com

Alec Overman - Computer Science, B.S., UC Riverside - [LinkedIn](https://www.linkedin.com/in/alec-overman-950a8226a/) - alecoverman68@gmail.com

Bryan Yu - Data Science, B.S., UC Riverside - [LinkedIn](https://www.linkedin.com/in/bryan-y-977a5421a/) - byu26169@gmail.com


<p align="right">(<a href="#readme-top">back to top</a>)</p>


<!-- MARKDOWN LINKS & IMAGES -->
[product-screenshot]: images/DSC2025-Poster-Team4.gif
[pytorch-url]: https://pytorch.org/
[pytorch]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white