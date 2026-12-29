using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests.ModelTests;
using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance.ModelTests;

public class FaissNoDataModelTests(FaissNoDataModelTests.Fixture fixture) : NoDataModelTests<string>(fixture), IClassFixture<FaissNoDataModelTests.Fixture>
{
    public new class Fixture : NoDataModelTests<string>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
