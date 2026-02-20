# Truncated Normal Sampling with Linear Constraints
# Implementation of the variance stabilizing Gibbs sampler
# for sampling from theta ~ N^T(mu, Sigma) on {theta: A*theta <= b}

#' Sample from truncated univariate normal
#' @param mu mean
#' @param sigma standard deviation
#' @param lower lower bound (can be -Inf)
#' @param upper upper bound (can be Inf)
#' @return scalar sample
rtruncnorm <- function(mu, sigma, lower = -Inf, upper = Inf) {
  if (lower >= upper) {
    stop("Lower bound must be less than upper bound")
  }
  
  # Standardize bounds
  a <- (lower - mu) / sigma
  b <- (upper - mu) / sigma
  
  # Sample using inverse CDF method
  Fa <- pnorm(a)
  Fb <- pnorm(b)
  
  u <- runif(1, Fa, Fb)
  z <- qnorm(u)
  
  return(mu + sigma * z)
}


#' Find the constraint interval for a single dimension
#' @param j dimension index
#' @param phi_minus_j vector of phi values excluding dimension j
#' @param D constraint matrix in transformed space
#' @param b constraint vector
#' @return list with lower and upper bounds
find_constraint_interval <- function(j, phi_minus_j, D, b) {
  k <- length(phi_minus_j) + 1
  d_j <- D[, j]
  
  # Get D_{(-j)} - all columns except j
  if (k == 1) {
    D_minus_j <- matrix(0, nrow = nrow(D), ncol = 0)
  } else if (j == 1) {
    D_minus_j <- D[, -1, drop = FALSE]
  } else if (j == k) {
    D_minus_j <- D[, -k, drop = FALSE]
  } else {
    D_minus_j <- D[, -j, drop = FALSE]
  }
  
  # Compute b - D_{(-j)} * phi_{(-j)}
  if (ncol(D_minus_j) > 0) {
    b_adjusted <- b - D_minus_j %*% phi_minus_j
  } else {
    b_adjusted <- b
  }
  
  # Find interval [l_j, u_j] from constraints d_j * phi_j <= b_adjusted
  lower <- -Inf
  upper <- Inf
  
  for (i in 1:length(d_j)) {
    if (abs(d_j[i]) < 1e-10) {
      # Constraint doesn't involve phi_j
      if (b_adjusted[i] < 0) {
        # Infeasible constraint
        return(list(lower = Inf, upper = -Inf))
      }
      next
    }
    
    # d_j[i] * phi_j <= b_adjusted[i]
    bound <- b_adjusted[i] / d_j[i]
    
    if (d_j[i] > 0) {
      # phi_j <= bound
      upper <- min(upper, bound)
    } else {
      # phi_j >= bound
      lower <- max(lower, bound)
    }
  }
  
  return(list(lower = lower, upper = upper))
}


#' Sample from truncated multivariate normal using Gibbs sampling
#' @param mu mean vector (k x 1)
#' @param Sigma covariance matrix (k x k)
#' @param A constraint matrix (m x k)
#' @param b constraint vector (m x 1)
#' @param n_samples number of samples to generate
#' @param burnin number of burnin iterations
#' @param thin thinning parameter (keep every thin-th sample)
#' @param init_theta initial value for theta (if NULL, uses mu)
#' @return matrix of samples (n_samples x k)
sample_truncated_normal <- function(mu, Sigma, A, b, 
                                   n_samples = 1000, 
                                   burnin = 1000, 
                                   thin = 1,
                                   init_theta = NULL) {
  
  k <- length(mu)
  
  # Step 1: Find Q such that Q * Sigma * Q' = I
  # Use Cholesky decomposition: Sigma = L * L'
  # Then Q = L^{-1}
  L <- chol(Sigma)  # R's chol gives upper triangular
  Q <- solve(t(L))  # Q such that Q * Sigma * Q' = I
  
  # Step 2: Transform to phi = Q * theta
  alpha <- Q %*% mu
  
  # Step 3: Transform constraints: D = A * Q^{-1}
  Q_inv <- solve(Q)
  D <- A %*% Q_inv
  
  # Initialize
  if (is.null(init_theta)) {
    # Start from mu if feasible, otherwise find feasible point
    if (all(A %*% mu <= b + 1e-10)) {
      phi <- alpha
    } else {
      # Simple initialization: try to find feasible point
      phi <- rep(0, k)
      if (!all(D %*% phi <= b + 1e-10)) {
        warning("Initial point not feasible. Using zero initialization.")
      }
    }
  } else {
    phi <- Q %*% init_theta
  }
  
  # Storage for samples
  total_iter <- burnin + n_samples * thin
  samples <- matrix(0, nrow = n_samples, ncol = k)
  
  # Gibbs sampler
  sample_idx <- 1
  for (iter in 1:total_iter) {
    # Update each component
    for (j in 1:k) {
      # Get phi_{(-j)}
      phi_minus_j <- phi[-j]
      
      # Find constraint interval S_j
      interval <- find_constraint_interval(j, phi_minus_j, D, b)
      
      # Sample phi_j | phi_{(-j)} ~ N(alpha_j, 1) truncated to [l_j, u_j]
      phi[j] <- rtruncnorm(alpha[j], 1, interval$lower, interval$upper)
    }
    
    # Store sample after burnin and thinning
    if (iter > burnin && (iter - burnin) %% thin == 0) {
      # Transform back to theta = Q^{-1} * phi
      theta <- Q_inv %*% phi
      samples[sample_idx, ] <- theta
      sample_idx <- sample_idx + 1
    }
    
    # Progress indicator
    if (iter %% 1000 == 0) {
      cat(sprintf("Iteration %d / %d\n", iter, total_iter))
    }
  }
  
  return(samples)
}


#' Check if samples satisfy constraints
#' @param samples matrix of samples (n x k)
#' @param A constraint matrix
#' @param b constraint vector
#' @return vector of logicals indicating constraint satisfaction
check_constraints <- function(samples, A, b) {
  violations <- A %*% t(samples) - b
  return(apply(violations, 2, function(x) all(x <= 1e-8)))
}


# Example usage
if (FALSE) {
  # Example 1: Simple 2D problem
  # theta ~ N(mu, Sigma) subject to theta_1 + theta_2 <= 1 and theta_1, theta_2 >= 0
  
  set.seed(123)
  k <- 2
  mu <- c(0.5, 0.3)
  Sigma <- matrix(c(1, 0.5, 0.5, 1), nrow = 2)
  
  # Constraints: theta_1 + theta_2 <= 1, -theta_1 <= 0, -theta_2 <= 0
  A <- matrix(c(1, 1,
                -1, 0,
                0, -1), nrow = 3, byrow = TRUE)
  b <- c(1, 0, 0)
  
  # Sample
  samples <- sample_truncated_normal(mu, Sigma, A, b, 
                                    n_samples = 5000, 
                                    burnin = 1000, 
                                    thin = 2)
  
  # Check constraints
  satisfied <- check_constraints(samples, A, b)
  cat(sprintf("Proportion of samples satisfying constraints: %.4f\n", mean(satisfied)))
  
  # Plot
  library(ggplot2)
  df <- data.frame(theta1 = samples[, 1], theta2 = samples[, 2])
  
  ggplot(df, aes(x = theta1, y = theta2)) +
    geom_point(alpha = 0.3, size = 0.5) +
    geom_density_2d(color = "red") +
    geom_abline(intercept = 1, slope = -1, linetype = "dashed") +
    geom_vline(xintercept = 0, linetype = "dashed") +
    geom_hline(yintercept = 0, linetype = "dashed") +
    xlim(-0.5, 1.5) + ylim(-0.5, 1.5) +
    coord_fixed() +
    theme_minimal() +
    ggtitle("Truncated Normal Samples with Linear Constraints")
  
  
  # Example 2: Higher dimensional problem
  set.seed(456)
  k <- 5
  mu <- rep(1, k)
  Sigma <- diag(k) + 0.3  # Add correlation
  
  # Constraints: sum(theta) <= 10, theta >= 0
  A <- rbind(rep(1, k), -diag(k))
  b <- c(10, rep(0, k))
  
  samples <- sample_truncated_normal(mu, Sigma, A, b,
                                    n_samples = 3000,
                                    burnin = 1000,
                                    thin = 2)
  
  # Check results
  satisfied <- check_constraints(samples, A, b)
  cat(sprintf("Proportion satisfying constraints: %.4f\n", mean(satisfied)))
  cat(sprintf("Mean of samples:\n"))
  print(colMeans(samples))
  cat(sprintf("Cov of samples:\n"))
  print(cov(samples))
  
  # Check sum constraint
  sums <- rowSums(samples)
  cat(sprintf("Range of sum(theta): [%.3f, %.3f]\n", min(sums), max(sums)))
  hist(sums, breaks = 50, main = "Distribution of sum(theta)")
  abline(v = 10, col = "red", lwd = 2)
}

