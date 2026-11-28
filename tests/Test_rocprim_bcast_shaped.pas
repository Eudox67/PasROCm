{------------------------------------------------------------------------------
  PasROCm - Free Pascal bindings for the AMD ROCm libraries.

  Copyright (c) 2024-2026 Eudox67

  MIT License

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
  THE SOFTWARE.

  This is an unofficial project and is not affiliated with or endorsed by AMD.
------------------------------------------------------------------------------}

{ Tests for rocprim_bcast_shaped_float, _half and _bf16.

  The two broadcast primitives differ in exactly one case: a shape that is not
  a trailing suffix. rocprim_bcast_op_* wraps the small operand's flat index,
  which is right for [1,16,192] + [192] and wrong for [1,C,1,W] + [1,C,1,1].
  These tests pin the second case, the reversed operand order (which the shaped
  primitive expresses with shapes instead of an op code), the 16-bit path, and
  the two refusals that would otherwise return quietly wrong numbers.

  Values are chosen so that the cyclic kernel passes element 0 and fails
  element 1: a first-element check would have blessed the bug this exists to
  catch. }
unit Test_rocprim_bcast_shaped;

{$mode objfpc}{$H+}

interface

uses
  SysUtils, fpcunit, testregistry,
  hip_runtime, hip_types, hip_error, rocblas, rocprim_bindings, rocm_test_utils;

type
  TTestRocprimBcastShaped = class(TTestCase)
  private
    function DevAlloc(ABytes: SizeUInt): Pointer;
    procedure DevFree(var P: Pointer);
    procedure UploadTo(const Dst: Pointer; const Src; ABytes: SizeUInt);
    procedure DownloadFrom(const Src: Pointer; var Dst; ABytes: SizeUInt);
    procedure RequireGpu;
  published
    procedure TestMiddleAxisChannelBias;
    procedure TestRowBiasSub;
    procedure TestReversedOperandsSub;
    procedure TestHalfMatchesFloat;
    procedure TestRejectsMismatchedVolume;
    procedure TestRejectsNonBroadcastAxis;
  end;

implementation

function TTestRocprimBcastShaped.DevAlloc(ABytes: SizeUInt): Pointer;
begin
  Result := nil;
  AssertEquals('hipMalloc', hipSuccess, hipMalloc(Result, ABytes));
end;

procedure TTestRocprimBcastShaped.DevFree(var P: Pointer);
begin
  if P <> nil then
  begin
    AssertEquals('hipFree', hipSuccess, hipFree(P));
    P := nil;
  end;
end;

procedure TTestRocprimBcastShaped.UploadTo(const Dst: Pointer; const Src; ABytes: SizeUInt);
begin
  AssertEquals('hipMemcpy host->device', hipSuccess,
    hipMemcpy(Dst, @Src, ABytes, hipMemcpyHostToDevice));
end;

procedure TTestRocprimBcastShaped.DownloadFrom(const Src: Pointer; var Dst; ABytes: SizeUInt);
begin
  AssertEquals('hipMemcpy device->host', hipSuccess,
    hipMemcpy(@Dst, Src, ABytes, hipMemcpyDeviceToHost));
end;

procedure TTestRocprimBcastShaped.RequireGpu;
var
  Count: Int32;
begin
  Count := 0;
  if hipGetDeviceCount(Count) <> hipSuccess then
    Count := 0;
  if Count = 0 then
    Ignore('no HIP device: the shim primitives need a GPU');
end;

procedure TTestRocprimBcastShaped.TestMiddleAxisChannelBias;
const
  C = 3;
  W = 5;
var
  dA, dB, dOut: Pointer;
  AShape, BShape, OShape: array[0..3] of Int64;
  A, Got: array[0..(C * W) - 1] of Single;
  BiasSmall: array[0..C - 1] of Single;
  I: Integer;
begin
  RequireGpu;
  { [1,C,1,W] + [1,C,1,1]: a per-channel bias, which is a convolution's bias add
    and the shape the cyclic primitive gets wrong (its answer is
    10 20 30 10 20 ...). Element 1 is the discriminator. }
  for I := 0 to High(A) do
    A[I] := 0.0;
  BiasSmall[0] := 10; BiasSmall[1] := 20; BiasSmall[2] := 30;

  AShape[0] := 1; AShape[1] := C; AShape[2] := 1; AShape[3] := W;
  BShape[0] := 1; BShape[1] := C; BShape[2] := 1; BShape[3] := 1;
  OShape := AShape;

  dA := DevAlloc(SizeOf(Single) * C * W);
  dB := DevAlloc(SizeOf(Single) * C);
  dOut := DevAlloc(SizeOf(Single) * C * W);
  try
    UploadTo(dA, A[0], SizeOf(A));
    UploadTo(dB, BiasSmall[0], SizeOf(BiasSmall));
    AssertEquals('shaped add succeeds', hipSuccess,
      rocprim_bcast_shaped_float(PSingle(dA), PSingle(dB), PSingle(dOut),
        @AShape[0], @BShape[0], @OShape[0], 4, C * W, 0, nil));
    DownloadFrom(dOut, Got[0], SizeOf(Got));
    for I := 0 to High(Got) do
      AssertEquals(Format('add: channel %d element %d', [I div W, I mod W]),
        10.0 * ((I div W) + 1), Got[I], 1e-5);
  finally
    DevFree(dOut); DevFree(dB); DevFree(dA);
  end;
end;

procedure TTestRocprimBcastShaped.TestRowBiasSub;
{ [2,4] - [2,1]: a row bias. The cyclic form answers -9 -8 -9 -8 ..., this must
  answer -9 -8 -7 -6. }
var
  dA, dB, dOut: Pointer;
  AShape, BShape, OShape: array[0..1] of Int64;
  A, Got: array[0..7] of Single;
  BiasPair: array[0..1] of Single;
  I: Integer;
begin
  RequireGpu;
  for I := 0 to High(A) do
    A[I] := I + 1;            { 1 2 3 4 5 6 7 8 }
  BiasPair[0] := 10; BiasPair[1] := 20;

  AShape[0] := 2; AShape[1] := 4;
  BShape[0] := 2; BShape[1] := 1;
  OShape[0] := 2; OShape[1] := 4;

  dA := DevAlloc(SizeOf(Single) * 8);
  dB := DevAlloc(SizeOf(Single) * 2);
  dOut := DevAlloc(SizeOf(Single) * 8);
  try
    UploadTo(dA, A[0], SizeOf(A));
    UploadTo(dB, BiasPair[0], SizeOf(BiasPair));
    AssertEquals('shaped sub succeeds', hipSuccess,
      rocprim_bcast_shaped_float(PSingle(dA), PSingle(dB), PSingle(dOut),
        @AShape[0], @BShape[0], @OShape[0], 2, 8, 1, nil));
    DownloadFrom(dOut, Got[0], SizeOf(Got));
    for I := 0 to 3 do
      AssertEquals(Format('row 0 element %d', [I]), -9.0 + I, Got[I], 1e-5);
    for I := 4 to 7 do
      AssertEquals(Format('row 1 element %d', [I]), -15.0 + (I - 4), Got[I], 1e-5);
  finally
    DevFree(dOut); DevFree(dB); DevFree(dA);
  end;
end;

procedure TTestRocprimBcastShaped.TestReversedOperandsSub;
{ The small operand on the left: [2,1] - [2,4]. There is no op code for this —
  the shapes say which side broadcasts — so it must give 9 8 7 6 / 15 14 13 12,
  the negation of the previous test, not an error and not the cyclic answer. }
var
  dA, dB, dOut: Pointer;
  AShape, BShape, OShape: array[0..1] of Int64;
  Big, Got: array[0..7] of Single;
  Small: array[0..1] of Single;
  I: Integer;
begin
  RequireGpu;
  for I := 0 to High(Big) do
    Big[I] := I + 1;
  Small[0] := 10; Small[1] := 20;

  AShape[0] := 2; AShape[1] := 1;
  BShape[0] := 2; BShape[1] := 4;
  OShape[0] := 2; OShape[1] := 4;

  dA := DevAlloc(SizeOf(Single) * 2);
  dB := DevAlloc(SizeOf(Single) * 8);
  dOut := DevAlloc(SizeOf(Single) * 8);
  try
    UploadTo(dA, Small[0], SizeOf(Small));
    UploadTo(dB, Big[0], SizeOf(Big));
    AssertEquals('reversed shaped sub succeeds', hipSuccess,
      rocprim_bcast_shaped_float(PSingle(dA), PSingle(dB), PSingle(dOut),
        @AShape[0], @BShape[0], @OShape[0], 2, 8, 1, nil));
    DownloadFrom(dOut, Got[0], SizeOf(Got));
    for I := 0 to 3 do
      AssertEquals(Format('row 0 element %d', [I]), 9.0 - I, Got[I], 1e-5);
    for I := 4 to 7 do
      AssertEquals(Format('row 1 element %d', [I]), 15.0 - (I - 4), Got[I], 1e-5);
  finally
    DevFree(dOut); DevFree(dB); DevFree(dA);
  end;
end;

procedure TTestRocprimBcastShaped.TestHalfMatchesFloat;
{ The 16-bit path is a separate kernel instantiation; a dispatch slip there
  would pass every float test. Values are exact in FP16 so the tolerance only
  has to cover the truncation, not the arithmetic. }
const
  C = 3;
  W = 5;
var
  dA, dB, dOut: Pointer;
  AShape, BShape, OShape: array[0..3] of Int64;
  AH, GH: array[0..(C * W) - 1] of rocblas_half;
  BH: array[0..C - 1] of rocblas_half;
  I: Integer;
begin
  RequireGpu;
  for I := 0 to High(AH) do
    AH[I] := SingleToHalf(0.0);
  BH[0] := SingleToHalf(10); BH[1] := SingleToHalf(20); BH[2] := SingleToHalf(30);

  AShape[0] := 1; AShape[1] := C; AShape[2] := 1; AShape[3] := W;
  BShape[0] := 1; BShape[1] := C; BShape[2] := 1; BShape[3] := 1;
  OShape := AShape;

  dA := DevAlloc(SizeOf(rocblas_half) * C * W);
  dB := DevAlloc(SizeOf(rocblas_half) * C);
  dOut := DevAlloc(SizeOf(rocblas_half) * C * W);
  try
    UploadTo(dA, AH[0], SizeOf(AH));
    UploadTo(dB, BH[0], SizeOf(BH));
    AssertEquals('shaped half add succeeds', hipSuccess,
      rocprim_bcast_shaped_half(Pointer(dA), Pointer(dB), Pointer(dOut),
        @AShape[0], @BShape[0], @OShape[0], 4, C * W, 0, nil));
    DownloadFrom(dOut, GH[0], SizeOf(GH));
    for I := 0 to High(GH) do
      AssertEquals(Format('half add: channel %d element %d', [I div W, I mod W]),
        10.0 * ((I div W) + 1), HalfToSingle(GH[I]), 1e-2);
  finally
    DevFree(dOut); DevFree(dB); DevFree(dA);
  end;
end;

procedure TTestRocprimBcastShaped.TestRejectsMismatchedVolume;
{ num_items must equal the output volume: otherwise the digit decomposition
  re-walks the cube and writes duplicated values, which is exactly the class of
  silent error the shaped primitive exists to remove. }
var
  dA, dB, dOut: Pointer;
  AShape, BShape, OShape: array[0..3] of Int64;
begin
  RequireGpu;
  AShape[0] := 1; AShape[1] := 3; AShape[2] := 1; AShape[3] := 5;
  BShape[0] := 1; BShape[1] := 3; BShape[2] := 1; BShape[3] := 1;
  OShape := AShape;

  dA := DevAlloc(SizeOf(Single) * 15);
  dB := DevAlloc(SizeOf(Single) * 3);
  dOut := DevAlloc(SizeOf(Single) * 15);
  try
    AssertEquals('15-element output refuses num_items = 16', hipErrorInvalidValue,
      rocprim_bcast_shaped_float(PSingle(dA), PSingle(dB), PSingle(dOut),
        @AShape[0], @BShape[0], @OShape[0], 4, 16, 0, nil));
    AssertEquals('15-element output refuses num_items = 14', hipErrorInvalidValue,
      rocprim_bcast_shaped_float(PSingle(dA), PSingle(dB), PSingle(dOut),
        @AShape[0], @BShape[0], @OShape[0], 4, 14, 0, nil));
  finally
    DevFree(dOut); DevFree(dB); DevFree(dA);
  end;
end;

procedure TTestRocprimBcastShaped.TestRejectsNonBroadcastAxis;
{ An operand axis is 1 or equal to the output's extent; 3 against 2 is not a
  broadcast, and indexing it would read a plausible-looking wrong element. }
var
  dA, dB, dOut: Pointer;
  AShape, BShape, OShape: array[0..1] of Int64;
begin
  RequireGpu;
  AShape[0] := 2; AShape[1] := 4;
  BShape[0] := 3; BShape[1] := 1;   { 3 does not broadcast to 2 }
  OShape[0] := 2; OShape[1] := 4;

  dA := DevAlloc(SizeOf(Single) * 8);
  dB := DevAlloc(SizeOf(Single) * 3);
  dOut := DevAlloc(SizeOf(Single) * 8);
  try
    AssertEquals('extent 3 cannot broadcast to 2', hipErrorInvalidValue,
      rocprim_bcast_shaped_float(PSingle(dA), PSingle(dB), PSingle(dOut),
        @AShape[0], @BShape[0], @OShape[0], 2, 8, 0, nil));
    AssertEquals('op code 4 is not one of add/sub/mul/div', hipErrorInvalidValue,
      rocprim_bcast_shaped_float(PSingle(dA), PSingle(dB), PSingle(dOut),
        @AShape[0], @BShape[0], @OShape[0], 2, 8, 4, nil));
  finally
    DevFree(dOut); DevFree(dB); DevFree(dA);
  end;
end;

initialization
  RegisterTest(TTestRocprimBcastShaped);

end.
