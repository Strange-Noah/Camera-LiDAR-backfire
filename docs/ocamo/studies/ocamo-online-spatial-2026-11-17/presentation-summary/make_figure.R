# Presentation adaptation of analyze.py Figure 1; existing evaluated CSVs only.
library(ggplot2)
library(patchwork)
library(grid)
args <- commandArgs(trailingOnly=TRUE)
out <- normalizePath(if(length(args)) args[1] else '.', mustWork=TRUE)
src <- file.path(dirname(out),'cpu-final-capacity-2026-11-18/recovered/outputs/figures')
d <- read.csv(file.path(src,'paired-detection.csv'))
a <- read.csv(file.path(src,'five-seed-detection.csv'))
stopifnot(nrow(d)==25L,nrow(a)==5L,all(table(d$sigma)==5L))
for(s in 1:5) {
 x <- d[d$sigma==s,]; y <- a[a$sigma==s,]
 stopifnot(abs(mean(x$corrected_mAP)-y$corrected_mAP_mean)<1e-12,
 abs(mean(x$delta_mAP)-y$delta_mAP_mean)<1e-12)
}
d$delta_mAP_pp <- 100*d$delta_mAP
d$delta_NDS_pp <- 100*d$delta_NDS
d$plot_sigma <- d$sigma + (d$seed-2)*0.075 # deterministic display offsets only
stopifnot(round(mean(d$delta_mAP_pp),4)==0.1845,
 round(mean(d$delta_NDS_pp),4)==0.1112)
write.csv(d,file.path(out,'underlying-paired-table.csv'),row.names=FALSE)
write.csv(a,file.path(out,'underlying-five-seed-summary.csv'),row.names=FALSE)
blue <- '#0072B2'; orange <- '#D55E00'; ink <- '#202C3A'; muted <- '#52616F'
perf <- rbind(data.frame(sigma=a$sigma,mean=100*a$perturbed_mAP_mean,sd=100*a$perturbed_mAP_sd,condition='Original Perturbed Fusion'),
 data.frame(sigma=a$sigma,mean=100*a$corrected_mAP_mean,sd=100*a$corrected_mAP_sd,condition='OCaMo-Corrected Fusion'))
refs <- data.frame(condition=c('Clean','LiDAR-only'),value=100*c(d$clean_mAP[1],d$lidar_mAP[1]))
lev <- c('Clean','LiDAR-only','Original Perturbed Fusion','OCaMo-Corrected Fusion')
cols <- setNames(c('#374151','#7B8490',blue,orange),lev)
base <- theme_minimal(base_size=13,base_family='Arial') + theme(
 plot.title=element_text(size=16,face='bold',color=ink,margin=margin(b=7)),
 plot.subtitle=element_text(size=10.5,color=muted,margin=margin(b=15)),
 axis.title=element_text(size=12,color=ink),axis.title.x=element_text(margin=margin(t=10)),
 axis.title.y=element_text(margin=margin(r=10)),axis.text=element_text(size=11,color=muted),
 panel.grid.minor=element_blank(),panel.grid.major.x=element_blank(),
 panel.grid.major.y=element_line(color='#E5E9ED',linewidth=.35),
 legend.position='bottom',legend.title=element_blank(),legend.text=element_text(size=10),
 plot.margin=margin(5,18,5,10),legend.margin=margin(t=10))
p1 <- ggplot(perf,aes(sigma,mean,color=condition)) +
 geom_hline(data=refs,aes(yintercept=value,color=condition,linetype=condition),linewidth=.8) +
 geom_errorbar(aes(ymin=mean-sd,ymax=mean+sd),width=.10,linewidth=.6,alpha=.75) +
 geom_line(linewidth=.9) + geom_point(size=2.9) +
 scale_color_manual(values=cols,breaks=lev) +
 scale_linetype_manual(values=c('Clean'='longdash','LiDAR-only'='dotted'),guide='none') +
 scale_x_continuous(breaks=1:5,limits=c(.75,5.25)) +
 scale_y_continuous(breaks=63:69,limits=c(62.5,69.05),expand=expansion(mult=0)) +
 labs(title='A  Detection performance',subtitle='Five-seed means; error bars show ±1 seed SD',
 x='Rotational noise σ (° per axis)',y='mAP (%)') + base +
 guides(color=guide_legend(nrow=2,byrow=TRUE,override.aes=list(linetype=c('longdash','dotted','solid','solid'),shape=c(NA,NA,16,16))))
p2 <- ggplot() + geom_hline(yintercept=0,color='#586573',linewidth=.7) +
 geom_hline(yintercept=mean(d$delta_mAP_pp),color=orange,linetype='longdash',linewidth=.7,alpha=.7) +
 geom_point(data=d,aes(plot_sigma,delta_mAP_pp,shape='Individual seed'),color=orange,alpha=.62,size=2.8) +
 geom_point(data=a,aes(sigma,100*delta_mAP_mean,shape='Five-seed mean'),color=ink,size=3.7) +
 scale_shape_manual(values=c('Individual seed'=16,'Five-seed mean'=18),breaks=c('Individual seed','Five-seed mean')) +
 scale_x_continuous(breaks=1:5,limits=c(.75,5.25)) +
 scale_y_continuous(breaks=seq(0,.4,.1),limits=c(-.025,.405),expand=expansion(mult=0),labels=function(x)sprintf('%.1f',x)) +
 labs(title='B  Paired detection recovery',subtitle='Overall mean: +0.1845 pp  ·  dashed line across all 25 pairs',
 x='Rotational noise σ (° per axis)',y='ΔmAP: Corrected − Perturbed (pp)') + base
panels <- p1+p2+plot_layout(widths=c(1.06,1))
render <- function() {
 grid.newpage()
 grid.text('Online Calibration Improves Alignment',x=.5,y=.955,gp=gpar(fontfamily='Arial',fontsize=24,fontface='bold',col=ink))
 grid.text('but Does Not Fully Restore Fusion Performance',x=.5,y=.907,gp=gpar(fontfamily='Arial',fontsize=24,fontface='bold',col=ink))
 grid.text('25 paired conditions  |  5 noise levels × 5 seeds  |  6,019 validation frames per condition  |  Preselection OFF',
 x=.5,y=.855,gp=gpar(fontfamily='Arial',fontsize=11.5,col=muted))
 print(panels,vp=viewport(x=.5,y=.525,width=.95,height=.60))
 grid.roundrect(x=.5,y=.145,width=.94,height=.105,r=unit(6,'pt'),gp=gpar(fill='#F2F5F7',col=NA))
 for(x in c(.338,.650)) grid.lines(x=c(x,x),y=c(.112,.179),gp=gpar(col='#D8E0E6',lwd=1))
 grid.text('76.6%',x=.18,y=.166,gp=gpar(fontfamily='Arial',fontsize=20,fontface='bold',col=ink))
 grid.text('of camera trajectories reduced rotational error',x=.18,y=.123,gp=gpar(fontfamily='Arial',fontsize=10.4,col=muted))
 grid.text('+0.1112 pp',x=.494,y=.166,gp=gpar(fontfamily='Arial',fontsize=20,fontface='bold',col=ink))
 grid.text('mean NDS difference',x=.494,y=.123,gp=gpar(fontfamily='Arial',fontsize=10.5,col=muted))
 grid.text('σ = 4° and 5°: below LiDAR-only',x=.812,y=.165,gp=gpar(fontfamily='Arial',fontsize=14.5,fontface='bold',col=ink))
 grid.text('Corrected five-seed means, for both mAP and NDS',x=.812,y=.123,gp=gpar(fontfamily='Arial',fontsize=10.3,col=muted))
 grid.text('Method: Corrected uses B64; historical references use the original inference path. Strict prediction identity failed despite accepted geometry/sample alignment.',
 x=.03,y=.064,just='left',gp=gpar(fontfamily='Arial',fontsize=9,col=muted))
 grid.text('Historical numerical differences limit attribution of small detection gains to calibration. SD denotes seed variability, not a confidence interval. pp = percentage points.',
 x=.03,y=.039,just='left',gp=gpar(fontfamily='Arial',fontsize=9,col=muted))
}
png(file.path(out,'OCaMo_BEVFusion_Spatial_Recovery.png'),width=3840,height=2160,res=240,type='quartz',bg='white');render();dev.off()

# SVG generated from the same evaluated coordinates by make_svg.py.
