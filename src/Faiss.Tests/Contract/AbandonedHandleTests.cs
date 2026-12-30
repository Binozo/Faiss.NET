using Faiss.Cpu.Indexes.Flat;
using Faiss.Cpu.Indexes.IVF;
using Faiss.Cpu.Indexes.Transform;
using Faiss.Cpu.Selectors;
using Faiss.Cpu.Transforms;
using Faiss.Models;
using Faiss.Tests.Infrastructure;
using Xunit;

namespace Faiss.Tests.Contract;

[Collection(CollectionName)]
public class AbandonedHandleTests
{
    public const string CollectionName = "AbandonsHandles";

    private const int Dimensions = 8;

    [Theory]
    [MemberData(nameof(OwnershipContractTests.Cases), MemberType = typeof(OwnershipContractTests))]
    public void Owning_NeverDisposed_IsSafeUnderGcPressure(OwnershipContractTests.OwnershipCase c)
    {
        for (var i = 0; i < 50; i++)
        {
            AttachAndAbandon(c);
        }

        CollectGarbage();
    }

    private static void AttachAndAbandon(OwnershipContractTests.OwnershipCase c) => _ = c.Attach(new IndexFlatL2(OwnershipContractTests.Dimensions), true).TotalCount;

    [Theory]
    [MemberData(nameof(WrappingContractTests.Cases), MemberType = typeof(WrappingContractTests))]
    public void WrappedCopies_FreeExactlyOnce_UnderGcPressure(WrappingContractTests.WrapCase c)
    {
        for (var i = 0; i < 20; i++)
        {
            using (var original = c.Build())
            {
                c.CloneOf(original).Dispose();
                WrappingContractTests.RoundTrip(c, original).Dispose();

                // Never disposed: only finalizers run.
                _ = c.CloneOf(original).TotalCount;
                _ = WrappingContractTests.RoundTrip(c, original).TotalCount;
            }
        }

        CollectGarbage();
    }

    [Fact]
    public void PreTransform_WithChainViews_NeverDisposed_IsSafeUnderGcPressure()
    {
        for (var i = 0; i < 50; i++)
        {
            Abandon();
        }

        CollectGarbage();

        static void Abandon()
        {
            var index = new IndexPreTransform<IndexFlatL2>(new IndexFlatL2(Dimensions), new NormalizationTransform(Dimensions), ownSubIndex: true);
            index.PrependTransform(new CenteringTransform(Dimensions));
            _ = index.TransformChain[0].DIn + index.TransformChain[1].DIn;
        }
    }

    [Fact]
    public void ScalarQuantizer_OutlivesAnUndisposedIndex()
    {
        var sq = Abandon();
        CollectGarbage();

        Assert.Equal(Dimensions, sq.Dimension);
        Assert.Equal(QuantizerType.QT_8bit, sq.QuantizerType);

        static ScalarQuantizer Abandon() => new IndexScalarQuantizer(Dimensions, QuantizerType.QT_8bit).ScalarQuantizer;
    }

    [Fact]
    public void ScalarQuantizer_OutlivesAnUndisposedIvfIndex()
    {
        var sq = Abandon();
        CollectGarbage();

        Assert.Equal(QuantizerType.QT_8bit, sq.QuantizerType);

        static ScalarQuantizer Abandon() => new IndexIVFScalarQuantizer<IndexFlatL2>(new IndexFlatL2(Dimensions), Dimensions, nlist: 2, QuantizerType.QT_8bit, ownQuantizer: true).ScalarQuantizer;
    }

    [Fact]
    public void Selector_Composition_KeepsItsAbandonedOperandAlive()
    {
        using var selector = IDSelector.Batch(1, 2).Not();
        CollectGarbage();

        SelectorContractTests.AssertMembership(selector, id => id is not (1 or 2));
    }

    [Theory]
    [MemberData(nameof(IndexCatalog.SelectorFloat), MemberType = typeof(IndexCatalog))]
    public void NegatedSelector_WithAnAbandonedOperand_ExcludesMatchingIds(IndexCase c)
    {
        const int k = 3;

        using var index = c.CreateIndex();
        var vectors = ParamsSearchContractTests.Populate(index, c);

        using var selector = IDSelector.Batch(0, 1, 2).Not();
        using var parameters = c.CreateParameters(selector);
        CollectGarbage();

        var distances = new float[k];
        var labels = new long[k];
        ParamsSearchContractTests.Params(index).SearchWithParams(1, vectors.AsSpan(0, c.Dimensions), k, parameters, distances, labels);

        long[] allowed = [3, 4, 5, 6, 7];
        var expected = ParamsSearchContractTests.RankAllowed(c, vectors.AsSpan(0, c.Dimensions), vectors, allowed).Take(k).ToArray();

        Assert.Equal(expected, labels);
    }

    private static void CollectGarbage()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }
}

[CollectionDefinition(AbandonedHandleTests.CollectionName, DisableParallelization = true)]
public sealed class AbandonsHandlesCollection : ICollectionFixture<PausedLeakDetection>;

public sealed class PausedLeakDetection : IDisposable
{
    private readonly HandleLeakDetector _detector;

    public PausedLeakDetection(HandleLeakDetector detector)
    {
        _detector = detector;
        _detector.SetPaused(true);
    }

    public void Dispose() => _detector.SetPaused(false);
}
