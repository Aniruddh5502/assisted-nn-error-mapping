---
Title: Testing Error Predictability of  GP models in FEA data. 
Description: Here we will test the correlation, calibration, MAE, RMSE of predicted error and Actual errors using GP models.
Draft: True
---

# TEST SETUP

- Now we must have the same base MLP as assisted_nn/ test case. So the test comes down to head to head assisted_nn's error_mapper model idea against the gaussian process model. Which leads to a fair comparison.
- Other wise we need to reproduce the same MLP. But that's not ideal.
- So we shall be using the previously trained MLP base model for forward pass.
- Copied the same primary.pt weights from assisted_nn to gaussian_process test case in model/ folder.


