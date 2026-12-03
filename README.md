---
Topic: Research on making a higher-correlation error/variance prediction system for better Absolute Error prediction.
Description: Investigate uncertainty prediction methods that correlate strongly with absolute error and give a better estimate of actual error in a surrogate model for SDOF compliant mechanical system static structural and modal analysis FEA data, as a regression problem.
Date: 12/03/2026
Draft: true
---
# Can I trust the UQ of Surrogate?

## 1. The Question
As we have UQ for surrogate models in various cases, here I am concerned about regression type problems with FEA simulations. Every UQ estimation we do is either from epistemic uncertainty quantification or analyzing the training data to estimate the aleatoric uncertainty in the data. But the problem with them is that they are probabilistic in nature and are statistical measures. A probability means nothing in real life unless we use it in the context of the law of the large numbers. But the question I want to ask is: if an error in any dimension of the prediction from the surrogate model is uncertain or not. Here I have a hypothesis that the error quantity of the model is not random/probabilistic in nature, it is input space dependent. The error quantity in each output dimension of a surrogate model is some function of the input space, given a smooth enough response manifold. And that this manifold of response error for each output dimension can be learned as an objective.

## Architecture Choice
First we tested some fancy architectures to see if they hold up with the expectations. We tested Ensemble Surrogates, SNGP, and Conformal Prediction on a multi-output regression problem using FEA data from an SDOF compliant mechanical systems static structural and modal analysis. From the results, we have seen that there is minimal relation/correlation between the error prediction from member variance in Ensemble and GP prediction from SNGP that does not strongly relate the error prediction with absolute error. Both of those test cases had <0.5 in both absolute Spearman and Pearson correlation. SNGP was deprecated and is no longer worked on; conformal prediction was also falsified by exchangeability demands on non-exchangeable parametric FEM manifolds.

Now for the idea that the error magnitude of a surrogate model's each output dimension is a function of the input space. And the error margin/magnitude changes predictably with the change of the input design point with respect to the design space including all input dimensions across all ranges of these variables. To test that out, we first train a vanilla neural network to predict FEA simulation outputs from parametric inputs (geometric parameters). Then we train it to predict the target set like the primary model. We can see the difference and range of error the secondary model can predict with some precision. Then we use the primary model to predict targets from the error_df.csv set of data. This created the training data for the Error Mapper neural network. After training, we run the primary model frozen on the held-out test set data and get predictions and compute the error quantity for each output dimension. Then we run the Error Mapper model on the held-out test set to predict errors per output dimension without shuffling. Then we compute Pearson and Spearman correlation for finding the linear and rank correlation between the predicted and absolute error.


### Cloning

```bash
git clone https://github.com/Aniruddh5502/assisted-nn-error-mapping.git
cd assisted-nn-error-mapping
```

### Installing prerequisites

```bash
pip install -r requirements.txt
```

### Test Commands
1. Running the simulation pipelines

```bash
python -m src.main
```

This is used to run Ansys simulations in the first steps to generate the dataset from whatever problem you are working upon. On which dataset we shall create separate dataset divisions and dataloaders to train each model and generate eval results.

2. Running the experiments — assisted_nn (current, now done)

```bash
cd tests
python -m assisted_nn.utils.data_loader
python -m assisted_nn.core.train
python -m assisted_nn.core.trainer_errormapper
python -m assisted_nn.src.main
```

## Files and Folders
```text
root
    ├─── config/             # Configuration settings
    ├─── data/               # All the datasets and Ansys Simulation files
    ├─── plots/              # plots from experiments
    ├─── reports/            # reports — filled with progress
    ├─── scaler/             # Dataset scaling data
    ├─── scripts/            # All scripts includes Ansys, simulations etc
    ├─── src/                # Contains core coders, scripts to run the pipeline
    ├─── tests/              # Ansys, Sim, Loop, etc tests
    |       ├─── ensemble_test/
    |       ├─── assisted_nn/
    |       ├─── conformal-prediction/
    |       └─── gaussian_process/
    ├─── writings/           # writing the papers and its drafts, notes etc
    ├─── .gitignore          # git settings
    ├─── README.md           # This file
    └─── requirements.txt    # Requirements or dependencies to run the experiments in python
```

## Experiments & Results
All experiments are judged on three metrics per experiment:
1. Correlation data (Pearson and Spearman)
2. MAE and RMSE
3. Calibration data

### Assisted Neural Network (done)
This experiment is complete. Results are recorded in reports/assisted_nn_report.md and tests/assisted_nn/results/analytics.md. The assisted neural network architecture builds on the hypothesis that input space dependent error behavior can be learned by a secondary vanilla neural network. The correlation study of the predictions with actual absolute error shows the following results.

| Target Name | Spearman | Pearson |
|-------------|----------|---------|
|max_stress_von_mises_error | 0.5597 | 0.6045 |
|max_deformation_error | 0.6690 | 0.5642 |
|mode_1_freq_error | 0.5182 | 0.6270 |
|mode_2_freq_error | 0.5623 | 0.7410 |
|mode_3_freq_error | 0.3046 | 0.5623 |
|mode_4_freq_error | 0.5229 | 0.6144 |

### Ensemble Neural Network (done)
These are the correlation results from the Ensemble Neural Network architecture that was experimented. From here we can see that the max bound of correlation in any case is max ~0.57, nowhere near the results of the Assisted Neural Network architecture.

| Target Name | Spearman | Pearson |
|-------------|----------|---------|
|max_stress_von_mises|0.3674|0.3431|
|max_deformation|0.0198|0.5780|
|mode_1_freq|0.4359|0.5520|
|mode_2_freq|0.4231|0.3729|
|mode_3_freq|0.4280|0.4146|
|mode_4_freq|0.4643|0.4458|

### Conformal Prediction
Not done.

### GP / Kriging Surrogate
Not done.

## Discussion
From the results noted above, we can see the correlation study of the predictions with actual absolute error. But as we test the other methods available in the industry, we clearly see that the assisted neural network architecture builds on the hypothesis of input space depending error behavior. As that becomes more predictable with respect to the input space, this becomes easier for a neural network to learn that and give a proper correlation that actually tracks the actual absolute error magnitudes.

We are now moving forward with the next experiment. The assisted neural network experiment is complete and its results are noted. The next experiment should continue the investigation of whether error in a surrogate model is input space dependent and can be learned as an objective.

TIME_STAMP: 2026-12-04 00:22:15
