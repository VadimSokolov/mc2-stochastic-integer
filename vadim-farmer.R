
##################################################################################
#
# max 143 x + 60 y   s.t. 0<x,y  ,  x+y<=75,  110x+30y <=4000 ,   120x+210y<=15000
#
###################################################################################

Farmer_MCMC <- function(niter,x0,kappa)
{
  # initial x
  x = x0

  output <- list(x = matrix(nrow=niter, ncol=2)
                 )

  for( i in 1:niter )
  {
    if( i%%100==0 ) cat("iteration ", i, "\n")

    x <- draw.x(x,kappa)

    output$x[i,] <- x 
  } 

  output
}


draw.x <- function(x,kappa)
{ 
  x[1] = rtexp_1(1,-143*kappa,min(75-x[2],(4000-30*x[2])/110,(15000-210*x[2])/120))

  x[2] = rtexp_1(1,-60*kappa,min(75-x[1],(4000-110*x[1])/30,(15000-120*x[1])/210))
   
 x
}




########################################################
#    Truncated exponential  on (0,t)   rate m>0
###########################################################  

itexp <- function(u, m, t) { -log(1-u*(1-exp(-t*m)))/m }
rtexp <- function(n, m, t) { itexp(runif(n), m, t) }

########################################################
#    Truncated exponential  on (0,t)   rate m<0
###########################################################  

itexp_1 <- function(u, m, t) { t-log(u+(1-u)*exp(t*m))/m}
rtexp_1 <- function(n, m, t) { itexp_1(runif(n), m, t) }


##   Example

pdf(file="vadim-farmer.pdf")
par(mfrow=c(2,2))

x0 = c(0,0)
kappa = 0.01
ans = Farmer_MCMC(10000,x0,kappa)

plot(ans$x[-(1:9100),1],ans$x[-(1:9100),2],xlab="x",ylab="y",col=4)
points(ans$x[-(1:9500),1],ans$x[-(1:9500),2],col="red")
points(ans$x[-(1:9900),1],ans$x[-(1:9900),2],col="green")
title("kappa=0.01, G=10000")

x0 = c(0,0)
kappa = 0.1
ans = Farmer_MCMC(10000,x0,kappa)

plot(ans$x[-(1:9100),1],ans$x[-(1:9100),2],xlab="x",ylab="y",col=4)
points(ans$x[-(1:9500),1],ans$x[-(1:9500),2],col="red")
points(ans$x[-(1:9900),1],ans$x[-(1:9900),2],col="green")
title("kappa=0.1")


x0 = c(0,0)
kappa = 1
ans = Farmer_MCMC(10000,x0,kappa)

plot(ans$x[-(1:9100),1],ans$x[-(1:9100),2],xlab="x",ylab="y",col=4)
points(ans$x[-(1:9500),1],ans$x[-(1:9500),2],col="red")
points(ans$x[-(1:9900),1],ans$x[-(1:9900),2],col="green")
title("kappa=1")


x0 = c(0,0)
kappa = 10
ans = Farmer_MCMC(100000,x0,kappa)

plot(ans$x[-(1:99100),1],ans$x[-(1:99100),2],xlab="x",ylab="y",col=4)
points(ans$x[-(1:99500),1],ans$x[-(1:99500),2],col="red")
points(ans$x[-(1:99900),1],ans$x[-(1:99900),2],col="green")
title("kappa=10, G=100000")

dev.off()
