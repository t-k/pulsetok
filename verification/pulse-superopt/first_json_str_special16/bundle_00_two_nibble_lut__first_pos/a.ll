; ModuleID = 'pulse_opt_target.c'
source_filename = "pulse_opt_target.c"
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx14.0.0"

; Function Attrs: mustprogress nofree norecurse nosync nounwind ssp willreturn memory(argmem: read) uwtable(sync)
define range(i32 0, 17) i32 @pulse_opt_target(ptr noundef readonly captures(none) %0) local_unnamed_addr #0 {
  %2 = load i8, ptr %0, align 1
  %3 = icmp ugt i8 %2, 31
  %4 = icmp ne i8 %2, 34
  %5 = and i1 %3, %4
  %6 = icmp ne i8 %2, 92
  %7 = and i1 %6, %5
  %8 = icmp sgt i8 %2, -1
  %9 = and i1 %8, %7
  br i1 %9, label %10, label %161

10:                                               ; preds = %1
  %11 = getelementptr inbounds nuw i8, ptr %0, i64 1
  %12 = load i8, ptr %11, align 1
  %13 = icmp ugt i8 %12, 31
  %14 = icmp ne i8 %12, 34
  %15 = and i1 %13, %14
  %16 = icmp ne i8 %12, 92
  %17 = and i1 %16, %15
  %18 = icmp sgt i8 %12, -1
  %19 = and i1 %18, %17
  br i1 %19, label %20, label %161

20:                                               ; preds = %10
  %21 = getelementptr inbounds nuw i8, ptr %0, i64 2
  %22 = load i8, ptr %21, align 1
  %23 = icmp ugt i8 %22, 31
  %24 = icmp ne i8 %22, 34
  %25 = and i1 %23, %24
  %26 = icmp ne i8 %22, 92
  %27 = and i1 %26, %25
  %28 = icmp sgt i8 %22, -1
  %29 = and i1 %28, %27
  br i1 %29, label %30, label %161

30:                                               ; preds = %20
  %31 = getelementptr inbounds nuw i8, ptr %0, i64 3
  %32 = load i8, ptr %31, align 1
  %33 = icmp ugt i8 %32, 31
  %34 = icmp ne i8 %32, 34
  %35 = and i1 %33, %34
  %36 = icmp ne i8 %32, 92
  %37 = and i1 %36, %35
  %38 = icmp sgt i8 %32, -1
  %39 = and i1 %38, %37
  br i1 %39, label %40, label %161

40:                                               ; preds = %30
  %41 = getelementptr inbounds nuw i8, ptr %0, i64 4
  %42 = load i8, ptr %41, align 1
  %43 = icmp ugt i8 %42, 31
  %44 = icmp ne i8 %42, 34
  %45 = and i1 %43, %44
  %46 = icmp ne i8 %42, 92
  %47 = and i1 %46, %45
  %48 = icmp sgt i8 %42, -1
  %49 = and i1 %48, %47
  br i1 %49, label %50, label %161

50:                                               ; preds = %40
  %51 = getelementptr inbounds nuw i8, ptr %0, i64 5
  %52 = load i8, ptr %51, align 1
  %53 = icmp ugt i8 %52, 31
  %54 = icmp ne i8 %52, 34
  %55 = and i1 %53, %54
  %56 = icmp ne i8 %52, 92
  %57 = and i1 %56, %55
  %58 = icmp sgt i8 %52, -1
  %59 = and i1 %58, %57
  br i1 %59, label %60, label %161

60:                                               ; preds = %50
  %61 = getelementptr inbounds nuw i8, ptr %0, i64 6
  %62 = load i8, ptr %61, align 1
  %63 = icmp ugt i8 %62, 31
  %64 = icmp ne i8 %62, 34
  %65 = and i1 %63, %64
  %66 = icmp ne i8 %62, 92
  %67 = and i1 %66, %65
  %68 = icmp sgt i8 %62, -1
  %69 = and i1 %68, %67
  br i1 %69, label %70, label %161

70:                                               ; preds = %60
  %71 = getelementptr inbounds nuw i8, ptr %0, i64 7
  %72 = load i8, ptr %71, align 1
  %73 = icmp ugt i8 %72, 31
  %74 = icmp ne i8 %72, 34
  %75 = and i1 %73, %74
  %76 = icmp ne i8 %72, 92
  %77 = and i1 %76, %75
  %78 = icmp sgt i8 %72, -1
  %79 = and i1 %78, %77
  br i1 %79, label %80, label %161

80:                                               ; preds = %70
  %81 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %82 = load i8, ptr %81, align 1
  %83 = icmp ugt i8 %82, 31
  %84 = icmp ne i8 %82, 34
  %85 = and i1 %83, %84
  %86 = icmp ne i8 %82, 92
  %87 = and i1 %86, %85
  %88 = icmp sgt i8 %82, -1
  %89 = and i1 %88, %87
  br i1 %89, label %90, label %161

90:                                               ; preds = %80
  %91 = getelementptr inbounds nuw i8, ptr %0, i64 9
  %92 = load i8, ptr %91, align 1
  %93 = icmp ugt i8 %92, 31
  %94 = icmp ne i8 %92, 34
  %95 = and i1 %93, %94
  %96 = icmp ne i8 %92, 92
  %97 = and i1 %96, %95
  %98 = icmp sgt i8 %92, -1
  %99 = and i1 %98, %97
  br i1 %99, label %100, label %161

100:                                              ; preds = %90
  %101 = getelementptr inbounds nuw i8, ptr %0, i64 10
  %102 = load i8, ptr %101, align 1
  %103 = icmp ugt i8 %102, 31
  %104 = icmp ne i8 %102, 34
  %105 = and i1 %103, %104
  %106 = icmp ne i8 %102, 92
  %107 = and i1 %106, %105
  %108 = icmp sgt i8 %102, -1
  %109 = and i1 %108, %107
  br i1 %109, label %110, label %161

110:                                              ; preds = %100
  %111 = getelementptr inbounds nuw i8, ptr %0, i64 11
  %112 = load i8, ptr %111, align 1
  %113 = icmp ugt i8 %112, 31
  %114 = icmp ne i8 %112, 34
  %115 = and i1 %113, %114
  %116 = icmp ne i8 %112, 92
  %117 = and i1 %116, %115
  %118 = icmp sgt i8 %112, -1
  %119 = and i1 %118, %117
  br i1 %119, label %120, label %161

120:                                              ; preds = %110
  %121 = getelementptr inbounds nuw i8, ptr %0, i64 12
  %122 = load i8, ptr %121, align 1
  %123 = icmp ugt i8 %122, 31
  %124 = icmp ne i8 %122, 34
  %125 = and i1 %123, %124
  %126 = icmp ne i8 %122, 92
  %127 = and i1 %126, %125
  %128 = icmp sgt i8 %122, -1
  %129 = and i1 %128, %127
  br i1 %129, label %130, label %161

130:                                              ; preds = %120
  %131 = getelementptr inbounds nuw i8, ptr %0, i64 13
  %132 = load i8, ptr %131, align 1
  %133 = icmp ugt i8 %132, 31
  %134 = icmp ne i8 %132, 34
  %135 = and i1 %133, %134
  %136 = icmp ne i8 %132, 92
  %137 = and i1 %136, %135
  %138 = icmp sgt i8 %132, -1
  %139 = and i1 %138, %137
  br i1 %139, label %140, label %161

140:                                              ; preds = %130
  %141 = getelementptr inbounds nuw i8, ptr %0, i64 14
  %142 = load i8, ptr %141, align 1
  %143 = icmp ugt i8 %142, 31
  %144 = icmp ne i8 %142, 34
  %145 = and i1 %143, %144
  %146 = icmp ne i8 %142, 92
  %147 = and i1 %146, %145
  %148 = icmp sgt i8 %142, -1
  %149 = and i1 %148, %147
  br i1 %149, label %150, label %161

150:                                              ; preds = %140
  %151 = getelementptr inbounds nuw i8, ptr %0, i64 15
  %152 = load i8, ptr %151, align 1
  %153 = icmp ugt i8 %152, 31
  %154 = icmp ne i8 %152, 34
  %155 = and i1 %153, %154
  %156 = icmp ne i8 %152, 92
  %157 = and i1 %156, %155
  %158 = icmp sgt i8 %152, -1
  %159 = and i1 %158, %157
  %160 = select i1 %159, i32 16, i32 15
  br label %161

161:                                              ; preds = %1, %10, %20, %30, %40, %50, %60, %70, %80, %90, %100, %110, %120, %130, %140, %150
  %162 = phi i32 [ 0, %1 ], [ 8, %80 ], [ 1, %10 ], [ %160, %150 ], [ 2, %20 ], [ 10, %100 ], [ 3, %30 ], [ 14, %140 ], [ 4, %40 ], [ 9, %90 ], [ 5, %50 ], [ 13, %130 ], [ 6, %60 ], [ 11, %110 ], [ 7, %70 ], [ 12, %120 ]
  ret i32 %162
}

attributes #0 = { mustprogress nofree norecurse nosync nounwind ssp willreturn memory(argmem: read) uwtable(sync) "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m5" "target-features"="+aes,+bf16,+bti,+ccidx,+complxnum,+crc,+cssc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fpac,+fullfp16,+hbc,+i8mm,+jsconv,+lse,+mte,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+sme,+sme-b16b16,+sme-f16f16,+sme-f64f64,+sme-i16i64,+sme2,+sme2p1,+spe-eef,+specres2,+ssbs,+sve-b16b16,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8.6a,+v8.7a,+v8a,+wfxt" }

!llvm.module.flags = !{!0, !1, !2, !3, !4}
!llvm.ident = !{!5}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 3]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 8, !"PIC Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 1}
!4 = !{i32 7, !"frame-pointer", i32 4}
!5 = !{!"Homebrew clang version 22.1.8"}
