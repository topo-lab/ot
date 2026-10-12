args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(jsonlite))
s <- fromJSON(args[1]); pkg <- args[2]; n <- s$n
rd <- function(k) readBin(s[[k]],double(),n=file.info(s[[k]])$size/8,endian="little")
x <- rd("x")
if (pkg=="TDA") {
 suppressPackageStartupMessages(library(TDA)); pts <- matrix(x,ncol=3,byrow=TRUE)
 call <- function() ripsDiag(pts,maxdimension=1,maxscale=s$threshold,library="GUDHI",printProgress=FALSE)$diagram
 keep <- function(r) as.vector(t(r))
} else if (pkg=="TDAstats") {
 suppressPackageStartupMessages(library(TDAstats)); pts <- matrix(x,ncol=3,byrow=TRUE)
 call <- function() calculate_homology(pts,dim=1,threshold=s$threshold,format="cloud",standardize=FALSE)
 keep <- function(r) as.vector(t(r))
} else {
 suppressPackageStartupMessages(library(transport)); C <- matrix(x,n,n,byrow=TRUE); a <- rep(1/n,n)
 call <- function() transport(a,a,costm=C,method="networkflow",threads=1)
 keep <- function(r) sum(r$mass*C[cbind(r$from,r$to)])
}
con <- file("stdin",open="r")
repeat {
 line <- readLines(con,n=1); if(!length(line))break;k <- as.integer(line)
 start <- proc.time()[[3]];r <- NULL
 for(i in seq_len(k))r <- call()
 ms <- (proc.time()[[3]]-start)*1000/k
 out <- as.list(keep(r));out <- lapply(out,function(v)if(is.finite(v))v else "inf")
 cat(toJSON(list(ms=ms,output=out),auto_unbox=TRUE,digits=16),"\n");flush.console()
}
