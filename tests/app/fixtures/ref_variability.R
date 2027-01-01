# Rscript ref_variability.R  (fixtures 폴더에서) — variability.py의 기준값
suppressMessages({library(metafor); library(clubSandwich)})
d <- read.csv("variability.csv"); d$es <- seq_len(nrow(d)); rho <- .5
a <- with(d, SD_treat^2/(N_treat*Mean_treat^2)); b <- with(d, SD_control^2/(N_control*Mean_control^2)); h <- 1/(2*(d$N_control-1))
e <- function(m) escalc(m, m1i=Mean_treat, sd1i=SD_treat, n1i=N_treat, m2i=Mean_control, sd2i=SD_control, n2i=N_control, data=d)
M <- list(lnRR=list(log(d$Mean_treat/d$Mean_control)+(a-b)/2, a+a^2/2+b+b^2/2, b+b^2/2),
          lnVR=list(e("VR")$yi, e("VR")$vi, h), lnCVR=list(e("VR")$yi - log(d$Mean_treat/d$Mean_control), a+b+e("VR")$vi, b+h))
# lnCVR은 Nakagawa 2015 원식. metafor 5.0.1의 escalc("CVR")은 평균 쪽 편향 보정 -(a-b)/2를 더 넣어 값이 조금 다르다.
ctrl <- with(d, paste(Study, Mean_control, SD_control, N_control))
out <- do.call(rbind, lapply(names(M), function(m) {
  y <- as.numeric(M[[m]][[1]]); v <- as.numeric(M[[m]][[2]]); pc <- M[[m]][[3]]; n <- nrow(d); V <- diag(v)
  for (i in 1:n) for (j in 1:n) if (i != j && d$Study[i] == d$Study[j]) V[i,j] <- if (ctrl[i] == ctrl[j]) pc[i] else rho*sqrt(v[i]*v[j])
  r <- rma.mv(y, V, random=~1|Study/es, data=d, method="REML", test="t"); p <- predict(r)
  ct <- coef_test(r, vcov="CR2", cluster=d$Study, test="Satterthwaite")
  data.frame(measure=m, est=r$b[1], lb=r$ci.lb, ub=r$ci.ub, p=r$pval, pi_lb=p$pi.lb, pi_ub=p$pi.ub, s3=r$sigma2[1], s2=r$sigma2[2], cr2_p=ct$p_Satt, y1=y[1], v1=v[1])
}))
write.csv(out, "ref_variability.csv", row.names=FALSE)
